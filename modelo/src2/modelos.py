"""
Modelos de src2 y la preparación de su entrada a partir de los puntos del esqueleto.

Todos reciben un lote de puntos P (B, T, 75, 3) (pose 33 + mano izquierda 21 + mano derecha 21, coordenadas x, y, z
normalizadas respecto a los hombros) y cada uno los convierte a su propia entrada con `preparar`:

    Conv1DModelo  (base)       misma arquitectura que src/entrenar_conv1d.py; entrada (B, T, 630) por fotograma:
                               posición + forma de la mano + velocidades
    Conv2DModelo  (propuesto)  misma arquitectura que src/entrenar_conv2d.py; entrada TSSI (B, T, 109, 9):
                               posición + velocidad + forma de la mano, columnas en orden del árbol del esqueleto
    STGCN         (nuevo)      red convolucional sobre el grafo del esqueleto (ST-GCN con adyacencia aprendida);
                               entrada (B, 9, T, 63): 63 articulaciones (21 de la pose + 42 de las manos)

Cada modelo separa `cuerpo` (extrae características) y `head` (la última capa lineal, una salida por seña):
así preentrenar.py puede entrenar el cuerpo con otras glosas y luego se cambia solo la cabeza.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MANO_IZQ, MANO_DER = 33, 54
POSE_SUB = [0, 2, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]   # sin piernas ni pies
VEL = 5.0                                                          # la velocidad es pequeña: se multiplica por 5


# ---------------------------------------------------------------------------- características comunes
def velocidad(A):
    """Diferencia entre fotogramas consecutivos (el primero queda en 0)."""
    V = torch.zeros_like(A)
    V[:, 1:] = A[:, 1:] - A[:, :-1]
    return V


def forma_manos(P):
    """Dedos respecto a la muñeca, divididos por el tamaño de la mano (0 si la mano no se detectó). (B,T,75,3)."""
    H = torch.zeros_like(P)
    for off in (MANO_IZQ, MANO_DER):
        h = P[:, :, off:off + 21]
        hay = (h.abs().sum((-1, -2)) > 1e-6).float()[..., None, None]
        rel = h - h[:, :, :1]
        tam = rel[..., :2].norm(dim=-1).amax(-1, keepdim=True)[..., None] + 1e-6
        H[:, :, off:off + 21] = rel / tam * hay
    return H


def a_puntos(X):
    """(N, T, 258) -> (N, T, 75, 3) en numpy. La visibilidad de la pose no se usa (las manos no la tienen)."""
    N, T, _ = X.shape
    pose = X[:, :, :132].reshape(N, T, 33, 4)[..., :3]
    izq = X[:, :, 132:195].reshape(N, T, 21, 3)
    der = X[:, :, 195:258].reshape(N, T, 21, 3)
    return np.concatenate([pose, izq, der], axis=2).astype("float32")


# ---------------------------------------------------------------------------- Conv1D (base)
class Conv1DModelo(nn.Module):
    """Misma arquitectura que la Conv1D de src/. Entrada (B, T, 630) -> puntaje de cada seña."""
    N_ENTRADA = 630

    def __init__(self, n_clases, dropout=0.5):
        super().__init__()
        bn = dict(eps=1e-3, momentum=0.01)
        self.cuerpo = nn.Sequential(
            nn.Conv1d(self.N_ENTRADA, 64, 3, padding=1), nn.ReLU(), nn.BatchNorm1d(64, **bn),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 3, padding=1), nn.ReLU(), nn.BatchNorm1d(128, **bn),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Dropout(dropout), nn.Linear(128, 64), nn.ReLU(), nn.Dropout(dropout),
        )
        self.head = nn.Linear(64, n_clases)

    @staticmethod
    def preparar(P):
        """Por fotograma: posición (pose sin piernas + manos), forma de la mano y la velocidad de ambas."""
        B, T = P.shape[:2]
        pos = torch.cat([P[:, :, POSE_SUB], P[:, :, MANO_IZQ:]], 2)          # 63 puntos
        H = forma_manos(P)[:, :, MANO_IZQ:]                                    # 42 puntos
        partes = [pos, H, velocidad(pos) * VEL, velocidad(H)]
        return torch.cat([a.reshape(B, T, -1) for a in partes], -1)          # 189 + 126 + 189 + 126 = 630

    def forward(self, x):
        return self.head(self.cuerpo(x.transpose(1, 2)))


# ---------------------------------------------------------------------------- Conv2D TSSI (propuesto)
def orden_tssi():
    """Columnas TSSI: recorrido en profundidad del árbol del esqueleto (109 columnas, 55 puntos)."""
    hijos = {}

    def unir(a, b):
        hijos.setdefault(a, []).append(b)

    for p in (2, 5, 9, 10):
        unir(0, p)
    unir(0, 11); unir(11, 13); unir(13, 15); unir(15, MANO_IZQ); unir(11, 23)
    unir(0, 12); unir(12, 14); unir(14, 16); unir(16, MANO_DER); unir(12, 24)
    for base in (MANO_IZQ, MANO_DER):
        for dedo in ([1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]):
            prev = base
            for j in dedo:
                unir(prev, base + j)
                prev = base + j

    def recorrer(n):
        seq = [n]
        for h in hijos.get(n, []):
            seq += recorrer(h) + [n]
        return seq

    return recorrer(0)


ORDEN_TSSI = orden_tssi()


class Conv2DModelo(nn.Module):
    """Misma arquitectura que la Conv2D de src/. Entrada (B, T, 109, 9) -> puntaje de cada seña."""

    def __init__(self, n_clases, dropout=0.5, T=48):
        super().__init__()
        bn = dict(eps=1e-3, momentum=0.01)
        columnas, canales = len(ORDEN_TSSI), 9
        self.cuerpo = nn.Sequential(
            nn.BatchNorm2d(canales, **bn),
            nn.Conv2d(canales, 32, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(32, **bn),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(64, **bn),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(64, **bn),
            nn.AvgPool2d((T // 4, 1)),
            nn.Flatten(),
            nn.Dropout(dropout), nn.Linear(64 * (columnas // 4), 64), nn.ReLU(), nn.Dropout(dropout),
        )
        self.head = nn.Linear(64, n_clases)

    @staticmethod
    def preparar(P):
        """Imagen esqueleto-temporal: posición, velocidad y forma de la mano en el orden del árbol."""
        img = torch.cat([P, velocidad(P) * VEL, forma_manos(P)], -1)
        return img[:, :, ORDEN_TSSI].contiguous()                             # (B, T, 109, 9)

    def forward(self, x):
        return self.head(self.cuerpo(x.permute(0, 3, 1, 2)))


# ---------------------------------------------------------------------------- ST-GCN (nuevo)
JUNTAS = POSE_SUB + list(range(MANO_IZQ, 75))                     # 63 articulaciones
_ARISTAS_POSE = [(0, 2), (0, 5), (2, 7), (5, 8), (9, 10), (0, 9), (0, 10), (0, 11), (0, 12), (11, 12), (11, 13),
                 (13, 15), (12, 14), (14, 16), (15, 17), (15, 19), (15, 21), (17, 19), (16, 18), (16, 20), (16, 22),
                 (18, 20), (11, 23), (12, 24), (23, 24), (15, MANO_IZQ), (16, MANO_DER)]   # muñeca pose <-> mano
_ARISTAS_MANO = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
                 (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


def adyacencia():
    """(3, V, V): la propia articulación, sus vecinos directos y los vecinos a 2 saltos (normalizados por fila)."""
    pos = {j: i for i, j in enumerate(JUNTAS)}
    V = len(JUNTAS)
    A = np.zeros((V, V), "float32")
    for a, b in _ARISTAS_POSE + [(o + a, o + b) for o in (MANO_IZQ, MANO_DER) for a, b in _ARISTAS_MANO]:
        A[pos[a], pos[b]] = A[pos[b], pos[a]] = 1
    A2 = ((A @ A) > 0).astype("float32") * (1 - A)
    np.fill_diagonal(A2, 0)

    def normal(M):
        d = M.sum(1, keepdims=True)
        d[d == 0] = 1
        return M / d

    return np.stack([np.eye(V, dtype="float32"), normal(A), normal(A2)])


class BloqueGCN(nn.Module):
    """Convolución en el grafo (entre articulaciones) + convolución temporal (9 fotogramas) + conexión residual."""

    def __init__(self, ci, co, A, stride=1, p=0.1, kt=9):
        super().__init__()
        self.register_buffer("A", torch.from_numpy(A))
        self.B = nn.Parameter(torch.zeros_like(self.A))           # conexiones extra aprendidas
        self.K, self.co = A.shape[0], co
        self.gcn = nn.Conv2d(ci, co * self.K, 1)
        self.bn = nn.BatchNorm2d(co)
        self.tcn = nn.Sequential(nn.Conv2d(co, co, (kt, 1), (stride, 1), (kt // 2, 0)), nn.BatchNorm2d(co),
                                 nn.Dropout(p))
        self.res = nn.Identity() if (ci == co and stride == 1) else \
            nn.Sequential(nn.Conv2d(ci, co, 1, (stride, 1)), nn.BatchNorm2d(co))

    def forward(self, x):                                          # (B, C, T, V)
        B_, _, T, V = x.shape
        h = self.gcn(x).view(B_, self.K, self.co, T, V)
        h = F.relu(self.bn(torch.einsum("bkctv,kvw->bctw", h, self.A + self.B)))
        return F.relu(self.tcn(h) + self.res(x))


class STGCN(nn.Module):
    """ST-GCN liviano. Entrada (B, 9, T, 63) -> puntaje de cada seña."""
    ANCHOS = (32, 32, 64, 64, 128)

    def __init__(self, n_clases, dropout=0.4, p=0.1):
        super().__init__()
        A = adyacencia()
        V = A.shape[1]
        self.bn0 = nn.BatchNorm1d(9 * V)                           # normaliza cada canal de cada articulación
        capas, ci = [], 9
        for i, co in enumerate(self.ANCHOS):
            capas.append(BloqueGCN(ci, co, A, 2 if (i > 0 and co != self.ANCHOS[i - 1]) else 1, p))
            ci = co
        self.bloques = nn.Sequential(*capas)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(ci, n_clases)

    @staticmethod
    def preparar(P):
        """Posición, velocidad y forma de la mano de las 63 articulaciones, en formato (B, 9, T, V)."""
        Pj, Hj = P[:, :, JUNTAS], forma_manos(P)[:, :, JUNTAS]
        return torch.cat([Pj, velocidad(Pj) * VEL, Hj], -1).permute(0, 3, 1, 2).contiguous()

    def cuerpo(self, x):
        B_, C, T, V = x.shape
        x = self.bn0(x.permute(0, 1, 3, 2).reshape(B_, C * V, T)).view(B_, C, V, T).permute(0, 1, 3, 2)
        return self.drop(self.bloques(x).mean((-1, -2)))          # promedio en tiempo y articulaciones

    def forward(self, x):
        return self.head(self.cuerpo(x))


def padres():
    """Padre de cada una de las 63 articulaciones en el árbol del esqueleto (recorrido desde la nariz)."""
    pos = {j: i for i, j in enumerate(JUNTAS)}
    vecinos = {i: [] for i in range(len(JUNTAS))}
    for a, b in _ARISTAS_POSE + [(o + a, o + b) for o in (MANO_IZQ, MANO_DER) for a, b in _ARISTAS_MANO]:
        vecinos[pos[a]].append(pos[b]); vecinos[pos[b]].append(pos[a])
    padre, cola = {pos[0]: pos[0]}, [pos[0]]
    while cola:
        n = cola.pop(0)
        for v in vecinos[n]:
            if v not in padre:
                padre[v] = n; cola.append(v)
    return [padre[i] for i in range(len(JUNTAS))]


PADRES = padres()


class STGCNHuesos(STGCN):
    """Mismo ST-GCN, pero cada articulación recibe su HUESO (vector desde su articulación padre): dirección y
    largo del segmento en lugar de la posición. Es el segundo flujo del enfoque de dos flujos (2s-AGCN);
    se combina con el ST-GCN de articulaciones en ensamble.py."""

    @staticmethod
    def preparar(P):
        Pj, Hj = P[:, :, JUNTAS], forma_manos(P)[:, :, JUNTAS]
        hay = (Pj.abs().sum(-1, keepdim=True) > 0).float()
        hay = hay * hay[:, :, PADRES]                              # hueso válido solo si se ven sus dos extremos
        B = (Pj - Pj[:, :, PADRES]) * hay
        BH = (Hj - Hj[:, :, PADRES]) * hay
        return torch.cat([B, velocidad(B) * VEL, BH], -1).permute(0, 3, 1, 2).contiguous()


MODELOS = {"conv1d": Conv1DModelo, "conv2d": Conv2DModelo, "stgcn": STGCN, "stgcn_huesos": STGCNHuesos}
