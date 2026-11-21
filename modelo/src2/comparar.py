"""
Tabla comparativa de todos los resultados guardados en data2/ (resultados_*.csv).

Ejecutar desde modelo/ después de entrenar:
    python src2/comparar.py
"""
import csv
import glob
import os

import numpy as np

import comun

filas = []
for ruta in sorted(glob.glob(os.path.join(comun.DATA, "resultados_*.csv"))):
    with open(ruta, encoding="utf-8") as fh:
        r = list(csv.DictReader(fh))
    if not r:
        continue
    acc = np.array([float(x["accuracy"]) for x in r]) * 100
    f1 = np.array([float(x["f1_macro"]) for x in r]) * 100
    filas.append((acc.mean(), r[0]["modelo"], len(r), acc.std(), f1.mean(), f1.std(), int(r[0]["parametros"]),
                  float(r[0]["tamano_kb"]), np.mean([float(x["ms_por_sena"]) for x in r])))

print(f"{'modelo':28s} {'semillas':>8s} {'accuracy (%)':>14s} {'F1 macro (%)':>14s} {'parámetros':>11s} "
      f"{'KB':>7s} {'ms/seña':>8s}")
for acc, nom, n, sa, f1, sf, par, kb, ms in sorted(filas, reverse=True):
    print(f"{nom:28s} {n:8d} {acc:8.1f} ± {sa:3.1f} {f1:8.1f} ± {sf:3.1f} {par:11,d} {kb:7.0f} {ms:8.2f}")
