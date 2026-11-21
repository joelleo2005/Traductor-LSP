"""
Paso 1b (opcional): extracción de landmarks de TODAS las glosas para el preentrenamiento.

Recorre los mismos tres datasets que procesar_todo.py, pero extrae todas las glosas (no solo las 18 de OBJETIVO),
con el mismo recorte y los mismos 48 fotogramas. El resultado se usa para preentrenar los modelos
(ver exp.py). Para evitar cualquier fuga de datos, en el preentrenamiento se EXCLUYEN las 10 señas de
comun.SEÑAS_USAR: el modelo nunca ve, antes del ajuste fino, ninguna muestra de las señas que luego se evalúan.

Guarda:
    data/X_pre.npy    (N, 48, 258) landmarks de cada seña
    data/y_pre.npy    (N,)         nombre de la glosa
    data/src_pre.npy  (N,)         dataset de origen (PERUSIL, APRENDO, PUCP)

Usa varios procesos en paralelo (MediaPipe corre en CPU). Ejecutar desde la carpeta modelo/:
    python mejoras/procesar_preentreno.py --procesos 8
"""
import argparse
import glob
import os
import time
from collections import Counter
from multiprocessing import Pool

import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))  # reutiliza src/ sin modificarlo
from procesar_todo import APRENDO, N_FRAMES, PERUSIL, PUCP, norm, recorte, keypoints_video
from eaf import leer_anotaciones

SALIDA_DIR = "data"
_holistic = None


def _iniciar():
    """Cada proceso crea su propio MediaPipe Holistic (mismos umbrales que procesar_todo.py)."""
    global _holistic
    import mediapipe as mp
    _holistic = mp.solutions.holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5)


def _procesar(tarea):
    """tarea = (fuente, video, [(glosa, ini_ms, fin_ms), ...]); ini/fin = None usa el video completo."""
    fuente, video, segmentos = tarea
    try:
        frames = keypoints_video(video, _holistic)
    except Exception as e:                                           # video dañado: se omite
        print("  error en", video, e)
        return []
    return [(fuente, glosa, recorte(frames, ini, fin).astype("float32")) for glosa, ini, fin in segmentos]


def tareas():
    """Lista de videos a procesar con sus glosas."""
    lista = []
    for fuente, base in (("PERUSIL", PERUSIL), ("APRENDO", APRENDO)):
        for v in sorted(glob.glob(os.path.join(base, "**", "*.mp4"), recursive=True)):
            glosa = norm(os.path.basename(v)[:-4].rsplit("_", 1)[0])
            lista.append((fuente, v, [(glosa, None, None)]))
    for carp in sorted(d for d in os.listdir(PUCP) if os.path.isdir(os.path.join(PUCP, d))):
        for v in sorted(glob.glob(os.path.join(PUCP, carp, "*.mp4"))):
            if "ORACION" not in os.path.basename(v).upper():
                lista.append(("PUCP", v, [(norm(carp), None, None)]))
                continue
            eaf = v.replace(".mp4", ".eaf")
            if not os.path.exists(eaf):
                continue
            seg = [(norm(et.rsplit("_", 1)[0]), i, f) for et, i, f in leer_anotaciones(eaf) if et]
            if seg:
                lista.append(("PUCP", v, seg))
    return lista


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procesos", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = ap.parse_args()
    lista = tareas()
    print(f"{len(lista)} videos ({sum(len(t[2]) for t in lista)} señas) con {args.procesos} procesos, "
          f"{N_FRAMES} fotogramas por seña")
    t0 = time.time()
    X, y, src = [], [], []
    with Pool(args.procesos, initializer=_iniciar) as pool:
        for k, res in enumerate(pool.imap(_procesar, lista, chunksize=4)):
            for fuente, glosa, kp in res:
                X.append(kp); y.append(glosa); src.append(fuente)
            if (k + 1) % 250 == 0:
                print(f"  {k + 1}/{len(lista)} videos | {len(y)} señas | {(time.time() - t0) / 60:.1f} min", flush=True)
    os.makedirs(SALIDA_DIR, exist_ok=True)
    np.save(os.path.join(SALIDA_DIR, "X_pre.npy"), np.array(X, dtype="float32"))
    np.save(os.path.join(SALIDA_DIR, "y_pre.npy"), np.array(y))
    np.save(os.path.join(SALIDA_DIR, "src_pre.npy"), np.array(src))
    c = Counter(y)
    print(f"\nListo en {(time.time() - t0) / 60:.1f} min: {len(y)} señas de {len(c)} glosas "
          f"({sum(1 for n in c.values() if n >= 10)} glosas con 10 o más muestras)")


if __name__ == "__main__":
    main()
