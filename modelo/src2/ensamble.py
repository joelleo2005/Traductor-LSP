"""
Ensamble de modelos DISTINTOS ya entrenados: promedia sus probabilidades en el conjunto de prueba de cada semilla.

Cada entrenar_*.py guarda data2/probs_<nombre>.npz con las probabilidades de prueba de cada semilla. Como todos usan
las mismas particiones, aquí se promedian por semilla, sin volver a entrenar. Modelos que se equivocan en muestras
distintas (p. ej. ST-GCN de articulaciones + ST-GCN de huesos + Conv2D) se corrigen entre sí.

No hay fuga de datos: no se elige nada con la prueba; el promedio es simple (mismo peso para cada modelo), salvo que
se indiquen pesos fijos con --pesos.

Ejecutar desde modelo/ (después de entrenar los modelos):
    python src2/ensamble.py --modelos stgcn_pre stgcn_huesos_pre
    python src2/ensamble.py --modelos stgcn_pre stgcn_huesos_pre conv2d_pre
    python src2/ensamble.py --modelos stgcn_pre conv2d_pre --pesos 2 1

Guarda resultados_<nombre>.csv, por_sena_<nombre>.csv y matriz_<nombre>.csv en data2/ (mismo formato que los
modelos), con nombre "ens_<modelo1>+<modelo2>...", así comparar.py y graficos.py los incluyen.
"""
import argparse
import csv
import os

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score, log_loss

import comun


def cargar(nombre):
    ruta = os.path.join(comun.DATA, f"probs_{nombre}.npz")
    if not os.path.exists(ruta):
        raise SystemExit(f"No existe {ruta}. Vuelve a entrenar ese modelo con la versión actual de src2 "
                         f"(las versiones anteriores no guardaban las probabilidades).")
    return np.load(ruta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelos", nargs="+", required=True, help="nombres de data2/probs_<nombre>.npz")
    ap.add_argument("--pesos", nargs="+", type=float, help="peso fijo de cada modelo (por defecto, todos iguales)")
    ap.add_argument("--nombre", help="nombre de salida (por defecto ens_<modelo1>+<modelo2>...)")
    args = ap.parse_args()
    if len(args.modelos) < 2:
        raise SystemExit("Indica al menos dos modelos")
    pesos = np.array(args.pesos or [1.0] * len(args.modelos), float)
    if len(pesos) != len(args.modelos):
        raise SystemExit("--pesos debe tener un valor por modelo")
    pesos = pesos / pesos.sum()
    datos = {m: cargar(m) for m in args.modelos}
    clases = list(datos[args.modelos[0]]["clases"])
    semillas = sorted(set.intersection(*[set(int(s) for s in d["semillas"]) for d in datos.values()]))
    if not semillas:
        raise SystemExit("Los modelos no tienen semillas en común")
    nombre = args.nombre or "ens_" + "+".join(args.modelos)

    print(f"Ensamble de {len(args.modelos)} modelos, semillas {semillas}, pesos {np.round(pesos, 3).tolist()}\n")
    filas, por_sena, matrices = [], [], []
    individuales = {m: [] for m in args.modelos}
    for s in semillas:
        y = datos[args.modelos[0]][f"y_{s}"]
        for m, d in datos.items():
            if not np.array_equal(d[f"y_{s}"], y):
                raise SystemExit(f"{m} no tiene la misma partición en la semilla {s}")
            individuales[m].append(float((d[f"prob_{s}"].argmax(1) == y).mean()))
        prob = sum(w * datos[m][f"prob_{s}"] for w, m in zip(pesos, args.modelos))
        pred = prob.argmax(1)
        acc, f1 = float((pred == y).mean()), float(f1_score(y, pred, average="macro"))
        perdida = float(log_loss(y, prob, labels=list(range(len(clases)))))
        filas.append((s, acc, f1, perdida))
        rep = classification_report(y, pred, labels=list(range(len(clases))), target_names=clases,
                                    zero_division=0, output_dict=True)
        por_sena.append((s, rep))
        matrices.append(confusion_matrix(y, pred, labels=list(range(len(clases)))))
        print(f"Semilla {s}: accuracy {acc * 100:.1f}% | F1 macro {f1 * 100:.1f}% | pérdida real {perdida:.3f}  "
              f"(individuales: " + ", ".join(f"{m} {individuales[m][-1] * 100:.1f}%" for m in args.modelos) + ")")

    a = np.array([f[1] for f in filas]) * 100
    f = np.array([f[2] for f in filas]) * 100
    print("\n" + "=" * 70 + f"\n RESUMEN {nombre} ({len(semillas)} semilla(s), prueba)\n" + "=" * 70)
    for m in args.modelos:
        v = np.array(individuales[m]) * 100
        print(f"  {m:28s} accuracy {v.mean():.1f} ± {v.std():.1f}%")
    print(f"  {'ENSAMBLE':28s} accuracy {a.mean():.1f} ± {a.std():.1f}%  |  F1 macro {f.mean():.1f} ± {f.std():.1f}%  |  "
          f"pérdida real {np.mean([x[3] for x in filas]):.3f}")

    # costo total: suma de los modelos (en el celular se ejecutarían todos)
    costo = {"parametros": 0, "tamano_kb": 0.0, "ms_por_sena": 0.0}
    for m in args.modelos:
        with open(os.path.join(comun.DATA, f"resultados_{m}.csv"), encoding="utf-8") as fh:
            r = list(csv.DictReader(fh))
        costo["parametros"] += int(r[0]["parametros"])
        costo["tamano_kb"] += float(r[0]["tamano_kb"])
        costo["ms_por_sena"] += float(np.mean([float(x["ms_por_sena"]) for x in r]))

    with open(os.path.join(comun.DATA, f"resultados_{nombre}.csv"), "w", encoding="utf-8") as fh:
        fh.write("modelo,semilla,accuracy,f1_macro,acc_validacion,epocas,minutos,parametros,tamano_kb,ms_por_sena\n")
        for s, acc, f1, _ in filas:
            fh.write(f"{nombre},{s},{acc:.4f},{f1:.4f},,,,{costo['parametros']},{costo['tamano_kb']:.1f},"
                     f"{costo['ms_por_sena']:.3f}\n")
    with open(os.path.join(comun.DATA, f"por_sena_{nombre}.csv"), "w", encoding="utf-8") as fh:
        fh.write("modelo,semilla,sena,precision,recall,f1,soporte\n")
        for s, rep in por_sena:
            for c in clases:
                m = rep[c]
                fh.write(f"{nombre},{s},{c},{m['precision']:.4f},{m['recall']:.4f},{m['f1-score']:.4f},"
                         f"{int(m['support'])}\n")
    with open(os.path.join(comun.DATA, f"matriz_{nombre}.csv"), "w", encoding="utf-8") as fh:
        fh.write("real," + ",".join(clases) + "\n")
        for c, fila in zip(clases, sum(matrices)):
            fh.write(c + "," + ",".join(str(int(v)) for v in fila) + "\n")
    print(f"\nGuardado en data2/: resultados_{nombre}.csv, por_sena_{nombre}.csv, matriz_{nombre}.csv")


if __name__ == "__main__":
    main()
