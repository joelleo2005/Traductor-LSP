"""
Paso 1: extracción de landmarks de TODAS las glosas de los tres datasets.

A diferencia de src/procesar_todo.py (que solo extrae 18 señas), aquí se extraen todas las glosas, porque se usan
para dos cosas:
    - las 10 señas de comun.VOCABULARIO  -> entrenamiento y evaluación
    - el resto de glosas                 -> preentrenamiento (preentrenar.py), sin ninguna seña del vocabulario

Cada seña se recorta igual que en src/ (fotogramas con manos visibles) y se lleva a 48 fotogramas.
Guarda en data2/:
    X_todo.npy    (N, 48, 258)  landmarks de cada seña
    y_todo.npy    (N,)          glosa
    src_todo.npy  (N,)          dataset de origen (PERUSIL, APRENDO o PUCP)

MediaPipe corre en CPU, por eso se usan varios procesos en paralelo (unos 20 minutos con 10 procesos).
Ejecutar desde la carpeta modelo/ (antes, cambiar las tres rutas de abajo):
    python src2/procesar_todo.py --procesos 10
"""
import argparse
import glob
import os
import time
import unicodedata
from collections import Counter
from multiprocessing import Pool

import cv2
import numpy as np

from eaf import leer_anotaciones
from keypoints import extraer_keypoints

# ===== CONFIGURACIÓN =====
N_FRAMES = 48
SALIDA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data2")
PERUSIL = r"C:\Users\Joel\Downloads\XXXX_LSP_peru1235_Videos\Videos\SEGMENTED_SIGN_ADJUSTED"
APRENDO = r"C:\Users\Joel\Downloads\2020-2021_LSP_peru1235_videos\Videos\SEGMENTED_SIGN"
PUCP = r"C:\Users\Joel\Downloads\2015-2023_LSP_peru1235_PUCP305_glosas (1)\5. Segundo avance (corregido)"

_holistic = None


def norm(s):
    """Unifica el nombre de una glosa: sin tildes, en mayúsculas y sin espacios a los lados ("mamá " -> "MAMA")."""
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().upper().strip()


def ajustar_longitud(sec, n=N_FRAMES):
    """Lleva una lista de fotogramas a exactamente n tomando índices equiespaciados (ceros si está vacía)."""
    sec = np.array(sec)
    if len(sec) == 0:
        return np.zeros((n, 258))
    return sec[np.linspace(0, len(sec) - 1, n).astype(int)]


def keypoints_video(ruta, holistic):
    """Lista con (tiempo_ms, vector_258, hay_manos) de cada fotograma del video."""
    cap = cv2.VideoCapture(ruta)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frames, i = [], 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        res = holistic.process(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        manos = bool(res.left_hand_landmarks or res.right_hand_landmarks)
        frames.append((i / fps * 1000, extraer_keypoints(res), manos))
        i += 1
    cap.release()
    return frames


def recorte(frames, ini=None, fin=None):
    """Fotogramas del intervalo [ini, fin] ms con manos visibles (todos si hay menos de 5), llevados a N_FRAMES."""
    sub = [(t, kp, m) for (t, kp, m) in frames if ini is None or ini <= t <= fin]
    con_manos = [kp for (_, kp, m) in sub if m]
    return ajustar_longitud(con_manos if len(con_manos) >= 5 else [kp for (_, kp, _) in sub])


def _iniciar():
    """Cada proceso crea su propio MediaPipe Holistic."""
    global _holistic
    import mediapipe as mp
    _holistic = mp.solutions.holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5)


def _procesar(tarea):
    """tarea = (fuente, video, [(glosa, ini_ms, fin_ms), ...]); ini/fin = None usa el video completo."""
    fuente, video, segmentos = tarea
    try:
        frames = keypoints_video(video, _holistic)
    except Exception as e:                                         # video dañado: se omite
        print("  error en", video, e)
        return []
    return [(fuente, glosa, recorte(frames, ini, fin).astype("float32")) for glosa, ini, fin in segmentos]


def tareas():
    """Lista de videos a procesar con sus glosas."""
    lista = []
    for fuente, base in (("PERUSIL", PERUSIL), ("APRENDO", APRENDO)):    # la glosa es el nombre del archivo
        for v in sorted(glob.glob(os.path.join(base, "**", "*.mp4"), recursive=True)):
            lista.append((fuente, v, [(norm(os.path.basename(v)[:-4].rsplit("_", 1)[0]), None, None)]))
    for carp in sorted(d for d in os.listdir(PUCP) if os.path.isdir(os.path.join(PUCP, d))):
        for v in sorted(glob.glob(os.path.join(PUCP, carp, "*.mp4"))):
            if "ORACION" not in os.path.basename(v).upper():           # video aislado: la glosa es la carpeta
                lista.append(("PUCP", v, [(norm(carp), None, None)]))
                continue
            eaf = v.replace(".mp4", ".eaf")                            # oración: tiempos del .eaf
            if os.path.exists(eaf):
                seg = [(norm(et.rsplit("_", 1)[0]), i, f) for et, i, f in leer_anotaciones(eaf) if et]
                if seg:
                    lista.append(("PUCP", v, seg))
    return lista


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procesos", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = ap.parse_args()
    lista = tareas()
    print(f"{len(lista)} videos ({sum(len(t[2]) for t in lista)} señas) con {args.procesos} procesos")
    t0 = time.time()
    X, y, src = [], [], []
    with Pool(args.procesos, initializer=_iniciar) as pool:
        for k, res in enumerate(pool.imap(_procesar, lista, chunksize=4)):
            for fuente, glosa, kp in res:
                X.append(kp); y.append(glosa); src.append(fuente)
            if (k + 1) % 250 == 0:
                print(f"  {k + 1}/{len(lista)} videos | {len(y)} señas | {(time.time() - t0) / 60:.1f} min", flush=True)
    os.makedirs(SALIDA_DIR, exist_ok=True)
    np.save(os.path.join(SALIDA_DIR, "X_todo.npy"), np.array(X, dtype="float32"))
    np.save(os.path.join(SALIDA_DIR, "y_todo.npy"), np.array(y))
    np.save(os.path.join(SALIDA_DIR, "src_todo.npy"), np.array(src))
    c = Counter(y)
    print(f"\nListo en {(time.time() - t0) / 60:.1f} min: {len(y)} señas de {len(c)} glosas")


if __name__ == "__main__":
    main()
