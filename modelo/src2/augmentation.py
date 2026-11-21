"""
Aumento de datos EN LÍNEA (en la GPU) sobre los puntos del esqueleto.

A diferencia de src/augmentation.py, que crea 8 copias fijas antes de entrenar, aquí cada lote recibe
transformaciones aleatorias nuevas en cada época: el modelo nunca ve dos veces exactamente la misma seña.

Entrada: P (B, T, 75, 3) -> 33 puntos de la pose + 21 de la mano izquierda + 21 de la derecha, con (x, y, z).
Los puntos no detectados están en 0 y siguen en 0 después del aumento (no se crean manos falsas).

Transformaciones (cada una con valores aleatorios distintos por muestra):
    espejo        la seña hecha con la otra mano (se invierte x y se intercambian izquierda y derecha)
    rotación      persona o cámara inclinada (± rot radianes)
    escala        persona más cerca o más lejos (+ una pequeña escala distinta en x e y)
    desplazamiento persona un poco movida en el cuadro
    ruido         temblor leve de la detección
    tiempo        recorte del inicio/fin y cambio no lineal de velocidad (interpolación lineal)
    borrar mano   la mano desaparece en un tramo corto (simula fallos de MediaPipe)

IMPORTANTE: solo se aplica al conjunto de entrenamiento (ver comun.entrenar).
"""
import torch

# Pares izquierdo/derecho de la pose de MediaPipe (la nariz, 0, no tiene par)
PARES_POSE = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (19, 20),
              (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
PERM_ESPEJO = list(range(75))
for _a, _b in PARES_POSE:
    PERM_ESPEJO[_a], PERM_ESPEJO[_b] = _b, _a
for _j in range(21):                                               # mano izquierda <-> mano derecha
    PERM_ESPEJO[33 + _j], PERM_ESPEJO[54 + _j] = 54 + _j, 33 + _j

AUMENTO = {
    "espejo": 0.5,      # probabilidad de reflejar la seña
    "rot": 0.25,        # rotación máxima en radianes (≈ 14°)
    "escala": 0.15,     # escala global entre e^-0.15 y e^0.15 (≈ 0.86 a 1.16)
    "aniso": 0.10,      # escala adicional distinta en x e y
    "shift": 0.10,      # desplazamiento máximo (en anchos de hombros)
    "jitter": 0.01,     # desviación del ruido gaussiano
    "tiempo": 0.15,     # fracción máxima recortada al inicio y al final
    "curva": 0.5,       # intensidad del cambio no lineal de velocidad
    "drop_mano": 0.2,   # probabilidad de borrar cada mano en un tramo (hasta 1/4 de la seña)
}


def espejo(P):
    """Refleja todas las señas del lote (x -> -x e intercambio izquierda/derecha)."""
    Pm = P[:, :, PERM_ESPEJO].clone()
    Pm[..., 0] *= -1
    return Pm


def aumentar(P, cfg=AUMENTO):
    """Devuelve una versión aumentada del lote P (B, T, 75, 3)."""
    B, T = P.shape[:2]
    dev = P.device
    U = lambda *forma: torch.rand(*forma, device=dev) * 2 - 1      # uniforme en [-1, 1]
    pres = (P.abs().sum(-1, keepdim=True) > 0).float()             # 1 donde el punto fue detectado

    # 1. espejo
    if cfg["espejo"] > 0:
        m = (torch.rand(B, device=dev) < cfg["espejo"])[:, None, None, None]
        P = torch.where(m, espejo(P), P)
        pres = torch.where(m, pres[:, :, PERM_ESPEJO], pres)

    # 2. rotación, escala y desplazamiento en el plano (x, y)
    ang = U(B) * cfg["rot"]
    sc = torch.exp(U(B, 1) * cfg["escala"])
    sxy = sc * torch.exp(U(B, 2) * cfg["aniso"])
    c, s = torch.cos(ang)[:, None, None], torch.sin(ang)[:, None, None]
    x, y = P[..., 0], P[..., 1]
    sh = U(B, 2) * cfg["shift"]
    xr = (c * x - s * y) * sxy[:, 0, None, None] + sh[:, 0, None, None]
    yr = (s * x + c * y) * sxy[:, 1, None, None] + sh[:, 1, None, None]
    P = torch.stack([xr, yr, P[..., 2] * sc[:, :, None]], -1)

    # 3. ruido (solo en los puntos detectados)
    P = (P + torch.randn_like(P) * cfg["jitter"]) * pres

    # 4. deformación temporal: recorte + velocidad no lineal, con interpolación lineal entre fotogramas
    if cfg["tiempo"] > 0:
        a = torch.rand(B, device=dev) * cfg["tiempo"] * (T - 1)
        b = (T - 1) - torch.rand(B, device=dev) * cfg["tiempo"] * (T - 1)
        u = torch.linspace(0, 1, T, device=dev)[None]
        u = u + U(B, 1) * cfg["curva"] * u * (1 - u)                # acelera o frena a mitad de la seña
        t = a[:, None] + (b - a)[:, None] * u
        t0 = t.floor().long().clamp(0, T - 1)
        t1 = (t0 + 1).clamp(max=T - 1)
        w = (t - t0.float())[:, :, None, None]
        i0 = t0[:, :, None, None].expand(-1, -1, 75, 3)
        i1 = t1[:, :, None, None].expand(-1, -1, 75, 3)
        pres = pres.gather(1, i0[..., :1]) * pres.gather(1, i1[..., :1])
        P = (P.gather(1, i0) * (1 - w) + P.gather(1, i1) * w) * pres

    # 5. borrar una mano en un tramo corto
    if cfg["drop_mano"] > 0:
        tt = torch.arange(T, device=dev)[None]
        for off in (33, 54):
            m = torch.rand(B, device=dev) < cfg["drop_mano"]
            largo = (torch.rand(B, device=dev) * 0.25 * T).long() + 1
            ini = (torch.rand(B, device=dev) * T).long()
            tramo = (tt >= ini[:, None]) & (tt < (ini + largo)[:, None]) & m[:, None]
            P[:, :, off:off + 21] = P[:, :, off:off + 21] * (~tramo)[:, :, None, None]
    return P
