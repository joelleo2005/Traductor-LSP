"""
Base común de src2: configuración, carga de datos, partición, entrenamiento y evaluación.

Diferencias con src/comun.py
    - VOCABULARIO nuevo de 10 señas, elegidas por frecuencia en los tres datasets y por ser distinguibles entre sí
      (ver README.md de src2). Los datos salen de data2/X_todo.npy (procesar_todo.py).
    - Aumento de datos EN LÍNEA en la GPU (augmentation.py): transformaciones nuevas en cada lote.
    - Optimizador AdamW con decaimiento de pesos y tasa de aprendizaje One-Cycle (sube y luego baja suavemente).
    - Preentrenamiento opcional con las demás glosas (preentrenar.py): si existe data2/preentreno_<modelo>.pt,
      el modelo empieza con ese cuerpo y solo la última capa se entrena desde cero.
    - Ensamble opcional: promedio de varios modelos entrenados con distinta inicialización (--ensamble N).

Se mantiene el mismo protocolo de evaluación que en src/: 80 % entrenamiento / 20 % prueba estratificado por seña,
15 % del entrenamiento como validación, semillas 1 a 5, y el aumento SOLO en entrenamiento (sin fuga de datos).
"""
import argparse
import gc
import math
import os
import random
import re
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

from augmentation import AUMENTO, aumentar, espejo
from modelos import MODELOS, a_puntos
from normalizar import normalizar

MODELO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(MODELO_DIR, "data2")

# ============================== CONFIGURACIÓN ==============================
VOCABULARIO = ["YO", "CUANTO", "CASA", "PENSAR", "VER", "MUJER", "COMER", "SI", "CAMINAR", "MAMA"]
VAL_SIZE = 0.15             # fracción del 80 % de entrenamiento usada como validación

CONFIG = {
    "epocas": 100,          # número fijo de épocas (sin parada temprana)
    "lote": 32,
    "lr": 2e-3,             # tasa máxima del One-Cycle
    "wd": 5e-2,             # decaimiento de pesos de AdamW (regularización)
    "suavizado": 0.1,       # label smoothing
    "interpolar_manos": True,
    "tta_espejo": False,    # promedia la predicción de la seña y de su versión reflejada
}
DROPOUT = {"conv1d": 0.5, "conv2d": 0.5, "stgcn": 0.4, "stgcn_huesos": 0.4}

PREENTRENO = {
    "epocas": 200,
    "lote": 64,
    "min_muestras": 4,      # glosas con al menos 4 muestras
}


# ============================== utilidades ==============================
def dispositivo():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def fijar_semilla(seed):
    """Hace reproducibles la partición del aumento, los pesos iniciales y el orden de los lotes."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def interpolar_manos(X, faltas):
    """Rellena los huecos interiores de las manos no detectadas por interpolación lineal (igual que en src/)."""
    X = X.copy()
    t = np.arange(X.shape[1])
    for k, ini in enumerate((132, 195)):
        for n in range(len(X)):
            vista = ~faltas[k][n]
            if vista.sum() < 2 or vista.all():
                continue
            primero, ultimo = np.argmax(vista), len(vista) - 1 - np.argmax(vista[::-1])
            hueco = ~vista & (t > primero) & (t < ultimo)
            if hueco.any():
                for c in range(ini, ini + 63):
                    X[n, hueco, c] = np.interp(t[hueco], t[vista], X[n, vista, c])
    return X


def preprocesar(X_crudo, interpolar=True):
    """Normaliza respecto a los hombros, deja en 0 las manos no detectadas e interpola sus huecos."""
    X = normalizar(X_crudo)
    faltas = []
    for ini, fin in ((132, 195), (195, 258)):
        falta = (X_crudo[:, :, ini:fin] == 0).all(-1)
        X[:, :, ini:fin][falta] = 0.0
        faltas.append(falta)
    return interpolar_manos(X, faltas) if interpolar else X


def cargar_todo():
    archivo = os.path.join(DATA, "X_todo.npy")
    if not os.path.exists(archivo):
        raise FileNotFoundError(f"No existe {archivo}: ejecutar antes python src2/procesar_todo.py")
    return np.load(archivo), np.load(os.path.join(DATA, "y_todo.npy")), np.load(os.path.join(DATA, "src_todo.npy"))


def cargar_datos(interpolar=CONFIG["interpolar_manos"]):
    """Señas de VOCABULARIO -> X (N, 48, 258) preprocesado, y (números), clases (orden alfabético), fuente."""
    X_crudo, y, fuente = cargar_todo()
    m = np.isin(y, VOCABULARIO)
    clases = sorted(VOCABULARIO)
    X = preprocesar(X_crudo[m].astype("float32"), interpolar)
    y_num = np.array([clases.index(g) for g in y[m]])
    print("Dataset:", X.shape, "-", len(clases), "señas")
    print("Por seña:", dict(sorted(Counter(y[m]).items())))
    print("Por dataset:", dict(Counter(fuente[m])))
    return X, y_num, clases, fuente[m]


def choca_con_vocabulario(glosa):
    """True si la glosa es del vocabulario o lo contiene (p. ej. CAMINAR-PERSONA): se excluye del preentrenamiento."""
    return glosa in VOCABULARIO or any(t in VOCABULARIO for t in re.split(r"[-_ ]+", glosa))


def cargar_preentreno(min_muestras=PREENTRENO["min_muestras"]):
    """Glosas que NO son del vocabulario (con al menos min_muestras) para el preentrenamiento."""
    X_crudo, y, _ = cargar_todo()
    m = np.array([not choca_con_vocabulario(g) for g in y])
    c = Counter(y[m])
    m &= np.array([c[g] >= min_muestras for g in y])
    clases = sorted(set(y[m]))
    X = preprocesar(X_crudo[m].astype("float32"))
    return X, np.array([clases.index(g) for g in y[m]]), clases


def particion(X, y_num, seed):
    """80/20 estratificado y 15 % del entrenamiento para validación (mismo esquema que src/comun.py)."""
    X_trv, X_te, y_trv, y_te = train_test_split(X, y_num, test_size=0.2, random_state=seed, stratify=y_num)
    X_tr, X_va, y_tr, y_va = train_test_split(X_trv, y_trv, test_size=VAL_SIZE, random_state=seed, stratify=y_trv)
    return X_tr, y_tr, X_va, y_va, X_te, y_te


def a_tensor(X, disp):
    return torch.from_numpy(a_puntos(X)).to(disp)


def ruta_preentreno(nombre):
    return os.path.join(DATA, f"preentreno_{nombre}.pt")


def construir(nombre, n_clases, dropout=None):
    return MODELOS[nombre](n_clases, dropout=DROPOUT[nombre] if dropout is None else dropout)


def predecir(modelo, P, tta=False, lote=256):
    """Probabilidades del modelo (sin aumento). Con tta=True promedia con la seña reflejada."""
    modelo.eval()
    salida = []
    with torch.no_grad():
        for i in range(0, len(P), lote):
            p = P[i:i + lote]
            pr = torch.softmax(modelo(modelo.preparar(p)), 1)
            if tta:
                pr = (pr + torch.softmax(modelo(modelo.preparar(espejo(p))), 1)) / 2
            salida.append(pr.cpu().numpy())
    return np.concatenate(salida)


def entrenar(modelo, P, y, cfg, P_va=None, y_va=None, mostrar=True):
    """Entrena con aumento en línea, AdamW y One-Cycle. Devuelve el historial por época.

    El modelo se optimiza con suavizado de etiquetas, pero en el historial se guarda la pérdida REAL (entropía
    cruzada sin suavizado) tanto en entrenamiento como en validación, para que las dos curvas sean comparables.
    Con suavizado 0.1 y 10 señas la pérdida suavizada nunca baja de ~0.5 aunque el modelo acierte todo.
    """
    disp = P.device
    yt = torch.from_numpy(np.asarray(y)).long().to(disp)
    opt = torch.optim.AdamW(modelo.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    pasos = cfg["epocas"] * math.ceil(len(P) / cfg["lote"])
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=pasos, pct_start=0.1)
    criterio = nn.CrossEntropyLoss(label_smoothing=cfg["suavizado"])
    hist = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}
    for ep in range(1, cfg["epocas"] + 1):
        modelo.train()
        orden = torch.randperm(len(P), device=disp)
        total, ok, n = 0.0, 0, 0
        for i in range(0, len(orden), cfg["lote"]):
            b = orden[i:i + cfg["lote"]]
            if len(b) < 2:                                         # BatchNorm necesita al menos 2 muestras
                continue
            logits = modelo(modelo.preparar(aumentar(P[b], AUMENTO)))
            loss = criterio(logits, yt[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            plan.step()
            real = F.cross_entropy(logits.detach(), yt[b])          # pérdida real (sin suavizado)
            total += real.item() * len(b); ok += (logits.argmax(1) == yt[b]).sum().item(); n += len(b)
        hist["loss"].append(total / n); hist["accuracy"].append(ok / n)
        if P_va is not None:
            pv = predecir(modelo, P_va)
            hist["val_loss"].append(float(-np.log(pv[np.arange(len(y_va)), y_va] + 1e-9).mean()))
            hist["val_accuracy"].append(float((pv.argmax(1) == y_va).mean()))
        if mostrar and (ep == 1 or ep % 25 == 0):
            extra = f" | val_loss {hist['val_loss'][-1]:.4f} | val_accuracy {hist['val_accuracy'][-1]:.4f}" \
                if P_va is not None else ""
            print(f"Época {ep:3d}/{cfg['epocas']} | loss {hist['loss'][-1]:.4f} | "
                  f"accuracy {hist['accuracy'][-1]:.4f}{extra} | lr {opt.param_groups[0]['lr']:.1e}", flush=True)
    return hist


def latencia_cpu(modelo, P, repeticiones=200):
    """Tiempo medio de inferencia de UNA seña en CPU (ms), incluida la preparación de la entrada."""
    modelo = modelo.to("cpu").eval()
    x = P[:1].cpu()
    with torch.no_grad():
        for _ in range(10):
            modelo(modelo.preparar(x))
        t = time.perf_counter()
        for _ in range(repeticiones):
            modelo(modelo.preparar(x))
    return (time.perf_counter() - t) / repeticiones * 1000


def imprimir_matriz(cm, clases):
    w = max(len(c) for c in clases)
    print("\n=== Matriz de confusión (fila = real, columna = predicho) ===")
    print(" " * (w + 2) + " ".join(f"{c[:7]:>7s}" for c in clases))
    for c, fila in zip(clases, cm):
        print(f"{c:>{w}s}  " + " ".join(f"{v:7d}" for v in fila))


def correr(nombre, X, y, clases, seed, cfg, usar_pre=True, ensamble=1, guardar_en=None):
    """Entrena (uno o varios modelos) en la partición de la semilla y evalúa en validación y prueba."""
    disp = dispositivo()
    X_tr, y_tr, X_va, y_va, X_te, y_te = particion(X, y, seed)
    print(f"Entrenamiento: {len(X_tr)} | validación: {len(X_va)} | prueba: {len(X_te)}")
    Ptr, Pva, Pte = a_tensor(X_tr, disp), a_tensor(X_va, disp), a_tensor(X_te, disp)
    pre = ruta_preentreno(nombre)
    usar_pre = usar_pre and os.path.exists(pre)
    prob_va, prob_te, hists = 0, 0, []
    t0 = time.time()
    for k in range(ensamble):
        fijar_semilla(seed + 1000 * k)                             # cada miembro del ensamble con otra inicialización
        modelo = construir(nombre, len(clases)).to(disp)
        if usar_pre:
            faltan = modelo.load_state_dict(torch.load(pre, map_location=disp), strict=False)
            assert all(c.startswith("head") for c in faltan.missing_keys), faltan
        if k == 0:
            n_params = sum(p.numel() for p in modelo.parameters()) + \
                sum(b.numel() for nom, b in modelo.named_buffers() if "running" in nom)
            print(f"{nombre} en {disp.type.upper()} | parámetros {n_params:,} | preentrenado: {usar_pre} | "
                  f"ensamble: {ensamble} | " + " ".join(f"{a}={b}" for a, b in cfg.items()))
        if ensamble > 1:
            print(f"--- modelo {k + 1}/{ensamble} del ensamble")
        hists.append(entrenar(modelo, Ptr, y_tr, cfg, Pva, y_va))
        prob_va = prob_va + predecir(modelo, Pva, cfg["tta_espejo"])
        prob_te = prob_te + predecir(modelo, Pte, cfg["tta_espejo"])
        if k == 0 and guardar_en:
            torch.save(modelo.state_dict(), guardar_en)
        if k == 0:
            ms = latencia_cpu(modelo, Pte) * ensamble
        del modelo
    pred_va, pred = prob_va.argmax(1), prob_te.argmax(1)
    rep = classification_report(y_te, pred, labels=list(range(len(clases))), target_names=clases,
                                zero_division=0, output_dict=True)
    r = {"acc_val": float((pred_va == y_va).mean()), "acc": float((pred == y_te).mean()),
         "f1": float(f1_score(y_te, pred, average="macro")), "epocas": cfg["epocas"],
         "min": (time.time() - t0) / 60, "params": n_params * ensamble, "kb": n_params * ensamble * 4 / 1024,
         "ms": ms, "por_sena": {c: rep[c] for c in clases},
         "cm": confusion_matrix(y_te, pred, labels=list(range(len(clases)))), "hist": hists[0],
         "pred": pred, "y_te": y_te, "prob_te": prob_te / ensamble}
    del Ptr, Pva, Pte
    gc.collect()
    if disp.type == "cuda":
        torch.cuda.empty_cache()
    return r


def guardar_resultados(nombre, semillas, resultados, clases):
    """CSV en data2/ con el mismo formato que src/ (resultados, por seña, matriz e historial)."""
    with open(os.path.join(DATA, f"resultados_{nombre}.csv"), "w", encoding="utf-8") as fh:
        fh.write("modelo,semilla,accuracy,f1_macro,acc_validacion,epocas,minutos,parametros,tamano_kb,ms_por_sena\n")
        for s, r in zip(semillas, resultados):
            fh.write(f"{nombre},{s},{r['acc']:.4f},{r['f1']:.4f},{r['acc_val']:.4f},{r['epocas']},{r['min']:.2f},"
                     f"{r['params']},{r['kb']:.1f},{r['ms']:.3f}\n")
    with open(os.path.join(DATA, f"por_sena_{nombre}.csv"), "w", encoding="utf-8") as fh:
        fh.write("modelo,semilla,sena,precision,recall,f1,soporte\n")
        for s, r in zip(semillas, resultados):
            for c, m in r["por_sena"].items():
                fh.write(f"{nombre},{s},{c},{m['precision']:.4f},{m['recall']:.4f},{m['f1-score']:.4f},"
                         f"{int(m['support'])}\n")
    with open(os.path.join(DATA, f"matriz_{nombre}.csv"), "w", encoding="utf-8") as fh:
        fh.write("real," + ",".join(clases) + "\n")
        for c, fila in zip(clases, sum(r["cm"] for r in resultados)):
            fh.write(c + "," + ",".join(str(int(v)) for v in fila) + "\n")
    # probabilidades de prueba de cada semilla: las usa ensamble.py para combinar modelos distintos
    np.savez(os.path.join(DATA, f"probs_{nombre}.npz"), semillas=np.array(semillas), clases=np.array(clases),
             **{f"prob_{s}": r["prob_te"] for s, r in zip(semillas, resultados)},
             **{f"y_{s}": r["y_te"] for s, r in zip(semillas, resultados)})
    with open(os.path.join(DATA, f"historial_{nombre}.csv"), "w", encoding="utf-8") as fh:
        fh.write("modelo,semilla,epoca,loss,accuracy,val_loss,val_accuracy\n")
        for s, r in zip(semillas, resultados):
            h = r["hist"]
            for e in range(len(h["loss"])):
                fh.write(f"{nombre},{s},{e + 1},{h['loss'][e]:.4f},{h['accuracy'][e]:.4f},"
                         f"{h['val_loss'][e]:.4f},{h['val_accuracy'][e]:.4f}\n")


def ejecutar(nombre):
    """Evaluación final de UN modelo en varias semillas (la usan entrenar_conv1d/conv2d/stgcn.py)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--semillas", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--sin-preentreno", action="store_true", help="no usar data2/preentreno_<modelo>.pt")
    ap.add_argument("--ensamble", type=int, default=1, help="número de modelos promediados por semilla")
    ap.add_argument("--tta", action="store_true", help="promediar también con la seña reflejada")
    ap.add_argument("--epocas", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--sufijo", default="", help="texto extra en el nombre de los archivos de resultados")
    args = ap.parse_args()
    cfg = dict(CONFIG)
    if args.epocas: cfg["epocas"] = args.epocas
    if args.lr: cfg["lr"] = args.lr
    if args.tta: cfg["tta_espejo"] = True
    usar_pre = not args.sin_preentreno and os.path.exists(ruta_preentreno(nombre))
    if not args.sin_preentreno and not usar_pre:
        print(f"AVISO: no existe {ruta_preentreno(nombre)}; se entrena desde cero "
              f"(ejecutar antes: python src2/preentrenar.py --modelo {nombre})")
    salida = nombre + ("_pre" if usar_pre else "") + (f"_ens{args.ensamble}" if args.ensamble > 1 else "") + \
        ("_tta" if args.tta else "") + args.sufijo
    disp = dispositivo()
    print("Dispositivo:", torch.cuda.get_device_name(0) if disp.type == "cuda" else "CPU (no se encontró GPU)")
    X, y, clases, _ = cargar_datos(cfg["interpolar_manos"])
    resultados = []
    for k, seed in enumerate(args.semillas):
        print("\n" + "#" * 70 + f"\n# {salida.upper()} - PARTICIÓN CON SEMILLA {seed}\n" + "#" * 70)
        r = correr(nombre, X, y, clases, seed, cfg, usar_pre, args.ensamble,
                   guardar_en=os.path.join(DATA, f"modelo_{salida}.pt") if k == 0 else None)
        print(f"\n>>> {salida}: accuracy en prueba = {r['acc'] * 100:.1f}%  |  F1 macro = {r['f1'] * 100:.1f}%  |  "
              f"validación = {r['acc_val'] * 100:.1f}%  |  {r['min']:.1f} min")
        print(classification_report(r["y_te"], r["pred"], labels=list(range(len(clases))), target_names=clases,
                                    digits=2, zero_division=0))
        imprimir_matriz(r["cm"], clases)
        resultados.append(r)
    a = np.array([r["acc"] for r in resultados]) * 100
    f = np.array([r["f1"] for r in resultados]) * 100
    print("\n" + "=" * 70 + f"\n RESUMEN {salida.upper()} ({len(resultados)} semilla(s), prueba)\n" + "=" * 70)
    print(f"Accuracy: {a.mean():.1f} ± {a.std():.1f}%  |  F1 macro: {f.mean():.1f} ± {f.std():.1f}%  |  "
          f"parámetros: {resultados[0]['params']:,}  |  tamaño: {resultados[0]['kb']:.0f} KB  |  "
          f"{np.mean([r['ms'] for r in resultados]):.2f} ms/seña (CPU)")
    guardar_resultados(salida, args.semillas, resultados, clases)
    print(f"\nGuardado en data2/: resultados_{salida}.csv, por_sena_{salida}.csv, matriz_{salida}.csv, "
          f"historial_{salida}.csv, probs_{salida}.npz, modelo_{salida}.pt")
