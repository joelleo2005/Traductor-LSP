"""Modelos clásicos (SVM, Random Forest, regresión logística, gradient boosting) sobre estadísticas de los landmarks.

Mismas particiones que src/comun.py (semillas, 80/20 estratificado). Ejecutar desde modelo/:
    python mejoras/clasicos.py --semillas 1 2 3
"""
import argparse
import os
import sys

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp  # noqa: E402
import comun  # noqa: E402


def descriptores(X, segmentos=4):
    """(N,T,258) -> (N,D): media, desviación, mín y máx de cada feature por tramo de la seña."""
    P = torch.from_numpy(exp.a_puntos(X))
    f = exp.features_frame(P).numpy()                              # (N,T,630)
    partes = []
    for tramo in np.array_split(np.arange(f.shape[1]), segmentos):
        s = f[:, tramo]
        partes += [s.mean(1), s.std(1)]
    partes += [f.min(1), f.max(1)]
    return np.concatenate(partes, 1)


MODELOS = {
    "svm_rbf": lambda: make_pipeline(StandardScaler(), SVC(C=10, gamma="scale", probability=True)),
    "logreg": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000)),
    "random_forest": lambda: RandomForestClassifier(800, max_features="sqrt", n_jobs=-1, random_state=0),
    "hist_gb": lambda: HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, random_state=0),
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--semillas", type=int, nargs="+", default=[1, 2, 3])
    a = ap.parse_args()
    X, y, clases = comun.cargar_datos()
    D = descriptores(X)
    print("Descriptores:", D.shape)
    for nombre, hacer in MODELOS.items():
        accs, f1s = [], []
        for s in a.semillas:
            Dtr, ytr, _, _, Dte, yte = exp.particion(D, y, s)       # se entrena sin la validación
            m = hacer().fit(Dtr, ytr)
            p = m.predict(Dte)
            accs.append((p == yte).mean()); f1s.append(f1_score(yte, p, average="macro"))
        accs, f1s = np.array(accs) * 100, np.array(f1s) * 100
        print(f"{nombre:14s} test {accs.mean():.1f}±{accs.std():.1f} | f1 {f1s.mean():.1f}", flush=True)
