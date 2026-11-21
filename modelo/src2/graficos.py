"""
Gráficos de resultados de src2, con la misma plantilla que src/graficos.py, a partir de los CSV de data2/
(los guardan los entrenar_*.py).

Ejecutar desde la carpeta modelo/ (después de entrenar):
    python src2/graficos.py                                          # todos los modelos con resultados en data2/
    python src2/graficos.py --modelos stgcn_pre                      # solo uno
    python src2/graficos.py --modelos conv1d_pre conv2d_pre stgcn_pre
(los nombres son los de data2/resultados_<nombre>.csv)

Crea en data2/graficos/ (para los modelos elegidos, en ese orden):
    01_accuracy_f1.png                     accuracy y F1 macro de cada modelo (media ± desviación)
    02_accuracy_por_semilla.png            accuracy de cada modelo en cada partición
    03_f1_por_sena.png                     F1 de cada seña
    NN_matriz_<modelo>.png                 matrices de confusión (en % de cada seña real)
    NN_curvas_<modelo>_semillaS.png        curvas de aprendizaje, un archivo por semilla
    NN_eficiencia.png                      parámetros, tamaño del modelo y tiempo de inferencia
"""
import argparse
import csv
import glob
import os

import matplotlib
matplotlib.use("Agg")                                   # guarda archivos sin abrir ventanas
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter, MaxNLocator

import comun

# ===== Estilo (el mismo de src/graficos.py) =====
COLOR_BASE = {"conv1d": "#2a78d6", "conv2d": "#eb6834", "stgcn": "#1f9e72"}      # azul / naranja / verde
COLOR_EXTRA = ["#8a5cd1", "#c8417a", "#6b7a1f", "#3a9bb4", "#9a6a2f"]           # variantes del mismo modelo
NOMBRE_BASE = {"conv1d": "Conv1D", "conv2d": "Conv2D", "stgcn": "ST-GCN"}
TEXTO, TEXTO_2, GRILLA = "#0b0b0b", "#52514e", "#e4e3df"
AZULES = LinearSegmentedColormap.from_list(            # escala secuencial de un solo tono
    "azules", ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"])
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.edgecolor": GRILLA, "axes.labelcolor": TEXTO_2, "xtick.color": TEXTO_2, "ytick.color": TEXTO_2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRILLA,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 100,
})
COLOR, NOMBRE = {}, {}                                  # se llenan en main() según los modelos elegidos


def base_de(modelo):
    """'stgcn_pre_ens5' -> 'stgcn'."""
    return next((b for b in NOMBRE_BASE if modelo == b or modelo.startswith(b + "_")), None)


def nombre_corto(modelo):
    """'stgcn_huesos_pre' -> 'ST-GCN huesos'."""
    b = base_de(modelo)
    if not b:
        return modelo
    resto = [t for t in modelo[len(b):].strip("_").split("_") if t and t != "pre"]
    return NOMBRE_BASE[b] + (" " + " ".join(resto) if resto else "")


def asignar_estilo(modelos):
    """Nombre para mostrar y color de cada modelo (la primera variante de cada arquitectura usa su color)."""
    usados, extra = set(), 0
    for m in modelos:
        b = base_de(m)
        resto = m[len(b):].strip("_").replace("_", ", ") if b else ""
        if m.startswith("ens_"):                                   # ensamble de ensamble.py
            NOMBRE[m] = "Ensamble (" + " + ".join(nombre_corto(x) for x in m[4:].split("+")) + ")"
            b = None
        else:
            NOMBRE[m] = (NOMBRE_BASE[b] + (f" ({resto})" if resto else "")) if b else m
        if b and b not in usados:
            COLOR[m] = COLOR_BASE[b]
            usados.add(b)
        else:
            COLOR[m] = COLOR_EXTRA[extra % len(COLOR_EXTRA)]
            extra += 1


def leer_csv(nombre):
    with open(os.path.join(comun.DATA, nombre), encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def guardar(fig, carpeta, archivo):
    """Guarda la figura como PNG (200 dpi, fondo blanco) y la cierra."""
    ruta = os.path.join(carpeta, archivo)
    fig.savefig(ruta, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  ", ruta)


def desplazamiento(k, n, ancho):
    """Posición horizontal de la barra del modelo k cuando hay n modelos agrupados."""
    return (k - (n - 1) / 2) * (ancho + 0.02)


def etiquetar_barras(ax, barras, fmt="{:.1f}", dy=1.0):
    """Escribe el valor encima de cada barra."""
    for b in barras:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + dy, fmt.format(h), ha="center", va="bottom",
                fontsize=9, color=TEXTO)


# ===== Gráficos =====
def g_accuracy_f1(res, carpeta):
    """01: barras de accuracy y F1 macro por modelo, con la desviación estándar como barra de error."""
    modelos = list(res)
    x = np.arange(2)
    ancho = 0.72 / len(modelos)
    fig, ax = plt.subplots(figsize=(6.5 if len(modelos) <= 3 else 8, 4.2))
    dmax = 0
    for k, m in enumerate(modelos):
        acc = np.array([float(r["accuracy"]) for r in res[m]]) * 100
        f1 = np.array([float(r["f1_macro"]) for r in res[m]]) * 100
        desv = [acc.std(), f1.std()]
        dmax = max(dmax, max(desv))
        b = ax.bar(x + desplazamiento(k, len(modelos), ancho), [acc.mean(), f1.mean()], ancho, yerr=desv,
                   capsize=4, color=COLOR[m], label=NOMBRE[m], error_kw={"elinewidth": 1, "ecolor": TEXTO_2})
        etiquetar_barras(ax, b, dy=max(desv) + 1)
    ax.set_xticks(x, ["Accuracy", "F1 macro"])
    ax.set_ylim(0, 100)
    ax.set_ylabel("%")
    ax.grid(axis="x", visible=False)
    n_sem = sorted({len(v) for v in res.values()})
    ax.set_title(f"Rendimiento en el conjunto de prueba ({'/'.join(map(str, n_sem))} particiones)", loc="left")
    ax.legend(loc="upper right", ncols=min(len(modelos), 3))
    guardar(fig, carpeta, "01_accuracy_f1.png")


def g_por_semilla(res, carpeta):
    """02: accuracy de cada modelo en cada semilla (partición)."""
    modelos = list(res)
    semillas = sorted({int(r["semilla"]) for v in res.values() for r in v})
    x = np.arange(len(semillas))
    ancho = 0.72 / len(modelos)
    fig, ax = plt.subplots(figsize=(7, 4))
    for k, m in enumerate(modelos):
        val = [next((float(r["accuracy"]) * 100 for r in res[m] if int(r["semilla"]) == s), 0)
               for s in semillas]                       # 0 si ese modelo no se corrió con esa semilla
        b = ax.bar(x + desplazamiento(k, len(modelos), ancho), val, ancho, color=COLOR[m], label=NOMBRE[m])
        etiquetar_barras(ax, b)
    ax.set_xticks(x, [f"Semilla {s}" for s in semillas])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Accuracy (%)")
    ax.grid(axis="x", visible=False)
    ax.set_title("Accuracy por partición (misma partición para todos los modelos)", loc="left")
    ax.legend(loc="upper right", ncols=min(len(modelos), 3))
    guardar(fig, carpeta, "02_accuracy_por_semilla.png")


def g_f1_por_sena(modelos, carpeta):
    """03: barras horizontales con el F1 de cada seña (ordenadas por el F1 del último modelo de la lista)."""
    f1 = {}
    for m in modelos:
        d = {}
        for r in leer_csv(f"por_sena_{m}.csv"):
            d.setdefault(r["sena"], []).append(float(r["f1"]) * 100)
        f1[m] = {s: float(np.mean(v)) for s, v in d.items()}
    senas = sorted(f1[modelos[-1]], key=lambda s: f1[modelos[-1]][s])
    y = np.arange(len(senas))
    alto = 0.76 / len(modelos)
    fig, ax = plt.subplots(figsize=(7, 0.25 * len(senas) * len(modelos) + 1.2))
    for k, m in enumerate(modelos):
        val = [f1[m][s] for s in senas]
        b = ax.barh(y - desplazamiento(k, len(modelos), alto), val, alto, color=COLOR[m], label=NOMBRE[m])
        for bb, v in zip(b, val):
            ax.text(v + 1, bb.get_y() + bb.get_height() / 2, f"{v:.0f}", va="center", fontsize=8, color=TEXTO_2)
    ax.set_yticks(y, senas)
    ax.set_xlim(0, 105)
    ax.set_xlabel("F1 (%)")
    ax.grid(axis="y", visible=False)
    ax.set_title("F1 por seña (promedio de las particiones)", loc="left")
    ax.legend(loc="lower right", ncols=min(len(modelos), 3))
    guardar(fig, carpeta, "03_f1_por_sena.png")


def g_matriz(modelo, carpeta, archivo):
    """Matriz de confusión en porcentaje de cada fila (la diagonal son los aciertos)."""
    filas = leer_csv(f"matriz_{modelo}.csv")
    clases = [c for c in filas[0] if c != "real"]
    cm = np.array([[float(f[c]) for c in clases] for f in filas])
    pct = 100 * cm / np.maximum(cm.sum(1, keepdims=True), 1)          # % de cada fila (seña real)
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    im = ax.imshow(pct, cmap=AZULES, vmin=0, vmax=100)
    for i in range(len(clases)):
        for j in range(len(clases)):
            if cm[i, j] > 0:
                ax.text(j, i, f"{pct[i, j]:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if pct[i, j] > 55 else TEXTO, fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(len(clases)), clases, rotation=45, ha="right")
    ax.set_yticks(range(len(clases)), clases)
    ax.set_xlabel("Seña predicha")
    ax.set_ylabel("Seña real")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("% de la seña real")
    cb.outline.set_visible(False)
    acc = 100 * np.trace(cm) / cm.sum()
    ax.set_title(f"Matriz de confusión {NOMBRE[modelo]} — accuracy global {acc:.1f}%\n"
                 f"(suma de todas las particiones, {int(cm.sum())} predicciones)", loc="left")
    guardar(fig, carpeta, archivo)


def g_curvas(modelo, carpeta, prefijo):
    """Un gráfico por semilla con las curvas de aprendizaje: loss (izquierda) y accuracy (derecha)."""
    if not os.path.exists(os.path.join(comun.DATA, f"historial_{modelo}.csv")):
        return                                                     # los ensambles no tienen curvas
    todas = leer_csv(f"historial_{modelo}.csv")
    for s in sorted({int(r["semilla"]) for r in todas}):
        filas = [r for r in todas if int(r["semilla"]) == s]
        ep = [int(r["epoca"]) for r in filas]
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
        for ax, clave, escala, titulo in ((a1, "loss", 1, "Pérdida (loss)"), (a2, "accuracy", 100, "Accuracy (%)")):
            ent = [float(r[clave]) * escala for r in filas]
            val = [float(r["val_" + clave]) * escala for r in filas]
            ax.plot(ep, ent, color="#2a78d6", lw=2, label="Entrenamiento")
            ax.plot(ep, val, color="#eb6834", lw=2, label="Validación")
            ax.set_xlabel("Época")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.set_title(titulo, loc="left")
            if clave == "loss":                          # recorta picos aislados (> 5 veces la mediana)
                med = float(np.median(ent + val))
                tope = max(v for v in ent + val if v <= 5 * med) * 1.08
                ax.set_ylim(0, tope)
                for e, v in zip(ep, val):
                    if v > tope:
                        ax.annotate(f"pico {v:.1f}", (e, tope), xytext=(6, -25), textcoords="offset points",
                                    fontsize=8, color=TEXTO_2, arrowprops={"arrowstyle": "-", "color": TEXTO_2})
        a2.set_ylim(0, 100)
        fig.suptitle(f"Curvas de aprendizaje {NOMBRE[modelo]} — semilla {s}", x=0.01, ha="left", fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.legend(*a1.get_legend_handles_labels(), loc="upper right", ncols=2, bbox_to_anchor=(1, 1.0))
        guardar(fig, carpeta, f"{prefijo}_curvas_{modelo.lower()}_semilla{s}.png")


def g_eficiencia(res, carpeta, archivo):
    """Costo computacional (parámetros, tamaño del modelo y milisegundos por seña)."""
    modelos = list(res)
    paneles = [("Parámetros", "parametros", "{:,.0f}"), ("Tamaño del modelo (KB)", "tamano_kb", "{:,.0f}"),
               ("Inferencia (ms por seña, CPU)", "ms_por_sena", "{:.2f}")]
    fig, axes = plt.subplots(1, 3, figsize=(11 if len(modelos) <= 3 else 14, 3.4))
    for ax, (titulo, col, fmt) in zip(axes, paneles):
        val = [float(np.mean([float(r[col]) for r in res[m]])) for m in modelos]
        b = ax.bar([NOMBRE[m] for m in modelos], val, 0.55, color=[COLOR[m] for m in modelos])
        for bb, v in zip(b, val):
            ax.text(bb.get_x() + bb.get_width() / 2, v * 1.02, fmt.format(v), ha="center", va="bottom",
                    fontsize=9, color=TEXTO)
        ax.set_ylim(0, max(val) * 1.18)
        ax.set_title(titulo, loc="left", fontsize=10)
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="y", labelsize=8)
        if len(modelos) > 3:
            ax.tick_params(axis="x", labelrotation=30, labelsize=8)
        if col == "parametros":
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    fig.suptitle("Costo computacional de cada modelo", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    guardar(fig, carpeta, archivo)


def main():
    """Lee los CSV de data2/ y genera todos los gráficos."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelos", nargs="+", help="nombres de data2/resultados_<nombre>.csv (por defecto, todos)")
    ap.add_argument("--salida", default=os.path.join(comun.DATA, "graficos"))
    args = ap.parse_args()
    disponibles = sorted(os.path.basename(r)[len("resultados_"):-4]
                         for r in glob.glob(os.path.join(comun.DATA, "resultados_*.csv")))
    if not disponibles:
        raise SystemExit("No hay resultados en data2/: ejecutar antes src2/entrenar_<modelo>.py")
    modelos = args.modelos or disponibles
    faltan = [m for m in modelos if m not in disponibles]
    if faltan:
        raise SystemExit(f"No hay resultados para {faltan}. Disponibles: {disponibles}")
    asignar_estilo(modelos)
    res = {m: leer_csv(f"resultados_{m}.csv") for m in modelos}

    os.makedirs(args.salida, exist_ok=True)
    print(f"Guardando en {args.salida}:")
    g_accuracy_f1(res, args.salida)
    g_por_semilla(res, args.salida)
    g_f1_por_sena(modelos, args.salida)
    n = len(modelos)
    for k, m in enumerate(modelos):
        g_matriz(m, args.salida, f"{4 + k:02d}_matriz_{m.lower()}.png")
        g_curvas(m, args.salida, f"{4 + n + k:02d}")
    g_eficiencia(res, args.salida, f"{4 + 2 * n:02d}_eficiencia.png")
    print("Listo.")


if __name__ == "__main__":
    main()
