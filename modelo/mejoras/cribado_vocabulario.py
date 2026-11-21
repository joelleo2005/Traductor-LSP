"""Cribado del nuevo vocabulario: validación cruzada 5-fold con ST-GCN sobre señas candidatas.

Muestra el recall de cada seña y sus confusiones principales para elegir 10 señas frecuentes y distinguibles.
Ejecutar desde modelo/:  python mejoras/cribado_vocabulario.py
"""
import os
import sys
from collections import Counter

import numpy as np
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp  # noqa: E402
import comun  # noqa: E402

CANDIDATAS = ["YO", "PENSAR", "TU", "MUJER", "DOS", "HOMBRE", "NO", "VER", "SI", "COMER", "BIEN", "YA", "CUANTO",
              "CAMINAR", "CASA", "MAMA", "UNO", "QUE", "DECIR", "IGUAL"]

if __name__ == "__main__":
    Xc = np.load(os.path.join(comun.DATA, "X_pre.npy")); yg = np.load(os.path.join(comun.DATA, "y_pre.npy"))
    m = np.isin(yg, CANDIDATAS)
    X = exp.preprocesar(Xc[m].astype("float32")); yg = yg[m]
    clases = sorted(set(yg)); y = np.array([clases.index(g) for g in yg])
    print(X.shape, dict(Counter(yg)))
    oof = np.zeros((len(y), len(clases)))
    cfg = {**exp.DEF, "modelo": "gcn", "anchos": [32, 32, 64, 64, 128]}
    for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(X, y)):
        Xa = np.concatenate([X[tr], X[te]]); ya = np.concatenate([y[tr], y[te]]); n = len(tr)
        exp.particion = lambda X_, y_, s, n=n: (X_[:n], y_[:n], X_[:50], y_[:50], X_[n:], y_[n:])
        r = exp.correr(Xa, ya, k, cfg)
        oof[te] = r["prob"]; print("fold", k, round(r["acc"], 3), flush=True)
    pred = oof.argmax(1)
    print("OOF accuracy (20 señas):", round((pred == y).mean() * 100, 1))
    for i, c in enumerate(clases):
        mm = y == i
        conf = Counter(clases[p] for p in pred[mm] if p != i).most_common(3)
        print(f"{c:10s} n={mm.sum():3d} recall {np.mean(pred[mm] == i) * 100:5.1f}  confunde con {conf}")
    np.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), "pesos", "oof_cribado.npy"), oof)
