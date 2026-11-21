"""
Paso 2 (recomendado): preentrenamiento con las glosas que NO son del vocabulario.

Con pocas muestras por seña, el modelo aprende mejor si antes ve miles de señas de otras glosas: así aprende
patrones generales de manos y movimiento. Luego, en entrenar_<modelo>.py, se conserva ese "cuerpo" y solo la
última capa (una salida por seña) se entrena desde cero.

No hay fuga de datos: se excluyen TODAS las muestras de las 10 señas de comun.VOCABULARIO (y glosas que las
contienen, p. ej. CAMINAR-PERSONA), por lo que ninguna muestra de prueba se usa aquí. Como no depende de la
partición, se hace una sola vez por modelo y sirve para las 5 semillas.

Guarda data2/preentreno_<modelo>.pt. Ejecutar desde modelo/:
    python src2/preentrenar.py --modelo conv1d
    python src2/preentrenar.py --modelo conv2d
    python src2/preentrenar.py --modelo stgcn
"""
import argparse

import numpy as np
import torch

import comun


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", required=True, choices=sorted(comun.MODELOS))
    ap.add_argument("--epocas", type=int, default=comun.PREENTRENO["epocas"])
    args = ap.parse_args()
    disp = comun.dispositivo()
    X, y, clases = comun.cargar_preentreno()
    print(f"Preentrenamiento {args.modelo}: {X.shape[0]} señas de {len(clases)} glosas (sin el vocabulario)")
    rng = np.random.RandomState(0)                                 # 10 % aparte solo para ver cómo va
    perm = rng.permutation(len(y))
    n_va = len(y) // 10
    P_tr, P_va = comun.a_tensor(X[perm[n_va:]], disp), comun.a_tensor(X[perm[:n_va]], disp)
    comun.fijar_semilla(0)
    modelo = comun.construir(args.modelo, len(clases)).to(disp)
    cfg = {**comun.CONFIG, "epocas": args.epocas, "lote": comun.PREENTRENO["lote"]}
    comun.entrenar(modelo, P_tr, y[perm[n_va:]], cfg, P_va, y[perm[:n_va]])
    cuerpo = {k: v for k, v in modelo.state_dict().items() if not k.startswith("head")}
    torch.save(cuerpo, comun.ruta_preentreno(args.modelo))
    print("Guardado:", comun.ruta_preentreno(args.modelo))


if __name__ == "__main__":
    main()
