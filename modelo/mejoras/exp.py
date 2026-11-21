"""Banco de experimentos para mejorar el accuracy (mismas particiones que comun.particion)."""
import argparse, json, math, os, sys, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)
import comun  # noqa

DEV = torch.device("cuda")
PARES_POSE = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (19, 20),
              (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
PERM = list(range(75))
for a, b in PARES_POSE:
    PERM[a], PERM[b] = b, a
for j in range(21):
    PERM[33 + j], PERM[54 + j] = 54 + j, 33 + j
POSE_SUB = [0, 2, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]


def a_puntos(X):
    N, T, _ = X.shape
    pose = X[:, :, :132].reshape(N, T, 33, 4)[..., :3]
    izq = X[:, :, 132:195].reshape(N, T, 21, 3)
    der = X[:, :, 195:258].reshape(N, T, 21, 3)
    return np.concatenate([pose, izq, der], axis=2).astype("float32")


# ---------------------------------------------------------------- aumento en GPU
def aumentar(P, cfg):
    """P: (B,T,75,3) con 0 en puntos no detectados."""
    B, T = P.shape[:2]
    pres = (P.abs().sum(-1, keepdim=True) > 0).float()          # (B,T,75,1)
    # espejo
    if cfg["espejo"] > 0:
        m = (torch.rand(B, device=DEV) < cfg["espejo"])
        Pm = P[:, :, PERM].clone(); Pm[..., 0] *= -1
        pm = pres[:, :, PERM]
        P = torch.where(m[:, None, None, None], Pm, P); pres = torch.where(m[:, None, None, None], pm, pres)
    # rotación + escala + desplazamiento (xy)
    ang = (torch.rand(B, device=DEV) * 2 - 1) * cfg["rot"]
    sc = torch.exp((torch.rand(B, 1, device=DEV) * 2 - 1) * cfg["escala"])
    sxy = sc * torch.exp((torch.rand(B, 2, device=DEV) * 2 - 1) * cfg["aniso"])
    c, s = torch.cos(ang), torch.sin(ang)
    x, y = P[..., 0], P[..., 1]
    xr = (c[:, None, None] * x - s[:, None, None] * y) * sxy[:, 0, None, None]
    yr = (s[:, None, None] * x + c[:, None, None] * y) * sxy[:, 1, None, None]
    sh = (torch.rand(B, 2, device=DEV) * 2 - 1) * cfg["shift"]
    xr = xr + sh[:, 0, None, None]; yr = yr + sh[:, 1, None, None]
    z = P[..., 2] * sc[:, :, None]
    P = torch.stack([xr, yr, z], -1)
    # jitter
    P = P + torch.randn_like(P) * cfg["jitter"]
    P = P * pres
    # deformación temporal (recorte + velocidad) con interpolación lineal
    if cfg["tiempo"] > 0:
        a = torch.rand(B, device=DEV) * cfg["tiempo"] * (T - 1)
        b = (T - 1) - torch.rand(B, device=DEV) * cfg["tiempo"] * (T - 1)
        u = torch.linspace(0, 1, T, device=DEV)[None]
        # distorsión no lineal suave de la velocidad
        g = (torch.rand(B, 1, device=DEV) * 2 - 1) * cfg["curva"]
        u = u + g * u * (1 - u)
        t = a[:, None] + (b - a)[:, None] * u                      # (B,T)
        t0 = t.floor().long().clamp(0, T - 1); t1 = (t0 + 1).clamp(max=T - 1)
        w = (t - t0.float())[:, :, None, None]
        idx0 = t0[:, :, None, None].expand(-1, -1, 75, 3); idx1 = t1[:, :, None, None].expand(-1, -1, 75, 3)
        P0, P1 = P.gather(1, idx0), P.gather(1, idx1)
        pr0 = pres.gather(1, idx0[..., :1]); pr1 = pres.gather(1, idx1[..., :1])
        P = P0 * (1 - w) + P1 * w
        pres = pr0 * pr1
        P = P * pres
    # borrado de una mano en un tramo
    if cfg["drop_mano"] > 0:
        for off in (33, 54):
            m = torch.rand(B, device=DEV) < cfg["drop_mano"]
            L = (torch.rand(B, device=DEV) * 0.25 * T).long() + 1
            st = (torch.rand(B, device=DEV) * T).long()
            tt = torch.arange(T, device=DEV)[None]
            seg = (tt >= st[:, None]) & (tt < (st + L)[:, None]) & m[:, None]
            P[:, :, off:off + 21] = P[:, :, off:off + 21] * (~seg)[:, :, None, None]
    return P


# ---------------------------------------------------------------- features
def features_frame(P, vel_scale=5.0):
    """(B,T,75,3) -> (B,T,F) para la Conv1D."""
    pose = P[:, :, POSE_SUB]
    manos = P[:, :, 33:75]
    pos = torch.cat([pose, manos], 2)                             # (B,T,63,3)
    forma = []
    for off in (33, 54):
        h = P[:, :, off:off + 21]
        hay = (h.abs().sum((-1, -2)) > 1e-6).float()[..., None, None]
        rel = h - h[:, :, :1]
        tam = rel[..., :2].norm(dim=-1).amax(-1, keepdim=True)[..., None] + 1e-6
        forma.append(rel / tam * hay)
    forma = torch.cat(forma, 2)                                   # (B,T,42,3)
    def vel(a):
        v = torch.zeros_like(a); v[:, 1:] = a[:, 1:] - a[:, :-1]
        return v
    B, T = P.shape[:2]
    feats = [pos, forma, vel(pos) * vel_scale, vel(forma)]
    return torch.cat([f.reshape(B, T, -1) for f in feats], -1)


ORDEN = None


def orden_tssi():
    MANO_IZQ, MANO_DER = 33, 54
    hijos = {}
    def unir(a, b): hijos.setdefault(a, []).append(b)
    for p in (2, 5, 9, 10): unir(0, p)
    unir(0, 11); unir(11, 13); unir(13, 15); unir(15, MANO_IZQ); unir(11, 23)
    unir(0, 12); unir(12, 14); unir(14, 16); unir(16, MANO_DER); unir(12, 24)
    for base in (MANO_IZQ, MANO_DER):
        for dedo in ([1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]):
            prev = base
            for j in dedo:
                unir(prev, base + j); prev = base + j
    def rec(n):
        s = [n]
        for h in hijos.get(n, []): s += rec(h) + [n]
        return s
    return rec(0)


def features_tssi(P, vel_scale=5.0):
    """(B,T,75,3) -> (B,C,T,109)."""
    V = torch.zeros_like(P); V[:, 1:] = P[:, 1:] - P[:, :-1]
    H = torch.zeros_like(P)
    for off in (33, 54):
        h = P[:, :, off:off + 21]
        hay = (h.abs().sum((-1, -2)) > 1e-6).float()[..., None, None]
        rel = h - h[:, :, :1]
        tam = rel[..., :2].norm(dim=-1).amax(-1, keepdim=True)[..., None] + 1e-6
        H[:, :, off:off + 21] = rel / tam * hay
    HV = torch.zeros_like(H); HV[:, 1:] = H[:, 1:] - H[:, :-1]
    img = torch.cat([P, V * vel_scale, H, HV], -1)[:, :, ORDEN]   # (B,T,109,12)
    return img.permute(0, 3, 1, 2).contiguous()


# ---------------------------------------------------------------- modelos
class ResBlock1D(nn.Module):
    def __init__(self, c, k, d, p):
        super().__init__()
        self.c1 = nn.Conv1d(c, c, k, padding=d * (k // 2), dilation=d)
        self.b1 = nn.BatchNorm1d(c)
        self.c2 = nn.Conv1d(c, c, k, padding=k // 2)
        self.b2 = nn.BatchNorm1d(c)
        self.dp = nn.Dropout(p)
    def forward(self, x):
        h = self.dp(F.gelu(self.b1(self.c1(x))))
        h = self.b2(self.c2(h))
        return F.gelu(x + h)


class Conv1DV2(nn.Module):
    def __init__(self, n_in, n_cls, c=128, bloques=3, k=5, p=0.2, dropout=0.4):
        super().__init__()
        self.bn0 = nn.BatchNorm1d(n_in)
        self.inp = nn.Sequential(nn.Conv1d(n_in, c, 1), nn.BatchNorm1d(c), nn.GELU(), nn.Dropout(p))
        capas = []
        for i in range(bloques):
            capas.append(ResBlock1D(c, k, 1 + i % 2, p))
            if i == 0: capas.append(nn.MaxPool1d(2))
        self.cuerpo = nn.Sequential(*capas)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * c, n_cls))
    def forward(self, x):                                          # x (B,T,F)
        x = self.bn0(x.transpose(1, 2))
        x = self.cuerpo(self.inp(x))
        x = torch.cat([x.mean(-1), x.amax(-1)], 1)
        return self.head(x)


class ResBlock2D(nn.Module):
    def __init__(self, ci, co, stride, p):
        super().__init__()
        self.c1 = nn.Conv2d(ci, co, 3, stride=stride, padding=1); self.b1 = nn.BatchNorm2d(co)
        self.c2 = nn.Conv2d(co, co, 3, padding=1); self.b2 = nn.BatchNorm2d(co)
        self.sk = None if (ci == co and stride == 1) else nn.Sequential(nn.Conv2d(ci, co, 1, stride=stride), nn.BatchNorm2d(co))
        self.dp = nn.Dropout2d(p)
    def forward(self, x):
        h = self.dp(F.gelu(self.b1(self.c1(x))))
        h = self.b2(self.c2(h))
        return F.gelu((x if self.sk is None else self.sk(x)) + h)


class Conv2DV2(nn.Module):
    def __init__(self, n_in, n_cls, anchos=(32, 64, 128), p=0.1, dropout=0.4):
        super().__init__()
        self.bn0 = nn.BatchNorm2d(n_in)
        self.stem = nn.Sequential(nn.Conv2d(n_in, anchos[0], 3, padding=1), nn.BatchNorm2d(anchos[0]), nn.GELU())
        capas, ci = [], anchos[0]
        for i, co in enumerate(anchos):
            capas.append(ResBlock2D(ci, co, 1 if i == 0 else 2, p)); ci = co
        self.cuerpo = nn.Sequential(*capas)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * ci, n_cls))
    def forward(self, x):                                          # (B,C,T,J)
        x = self.cuerpo(self.stem(self.bn0(x)))
        x = torch.cat([x.mean((-1, -2)), x.amax((-1, -2))], 1)
        return self.head(x)


# ---------------------------------------------------------------- ST-GCN (grafo del esqueleto)
JUNTAS = POSE_SUB + list(range(33, 75))                            # 21 de la pose + 42 de las manos = 63
_ARISTAS_POSE = [(0, 2), (0, 5), (2, 7), (5, 8), (9, 10), (0, 9), (0, 10), (0, 11), (0, 12), (11, 12), (11, 13),
                 (13, 15), (12, 14), (14, 16), (15, 17), (15, 19), (15, 21), (17, 19), (16, 18), (16, 20), (16, 22),
                 (18, 20), (11, 23), (12, 24), (23, 24), (15, 33), (16, 54)]
_ARISTAS_MANO = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
                 (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


def adyacencia():
    """Matrices (3, V, V): identidad, vecinos normalizados y vecinos de 2 saltos normalizados."""
    pos = {j: i for i, j in enumerate(JUNTAS)}
    V = len(JUNTAS)
    A = np.zeros((V, V), "float32")
    aristas = list(_ARISTAS_POSE) + [(o + a, o + b) for o in (33, 54) for a, b in _ARISTAS_MANO]
    for a, b in aristas:
        A[pos[a], pos[b]] = A[pos[b], pos[a]] = 1
    def normal(M):
        d = M.sum(1, keepdims=True); d[d == 0] = 1
        return M / d
    A2 = ((A @ A) > 0).astype("float32"); np.fill_diagonal(A2, 0); A2 = A2 * (1 - A)
    return np.stack([np.eye(V, dtype="float32"), normal(A), normal(A2)])


def features_gcn(P, vel_scale=5.0):
    """(B,T,75,3) -> (B,9,T,63): posición, velocidad y forma de la mano (respecto a la muñeca)."""
    H = torch.zeros_like(P)
    for off in (33, 54):
        h = P[:, :, off:off + 21]
        hay = (h.abs().sum((-1, -2)) > 1e-6).float()[..., None, None]
        rel = h - h[:, :, :1]
        tam = rel[..., :2].norm(dim=-1).amax(-1, keepdim=True)[..., None] + 1e-6
        H[:, :, off:off + 21] = rel / tam * hay
    Pj, Hj = P[:, :, JUNTAS], H[:, :, JUNTAS]
    V = torch.zeros_like(Pj); V[:, 1:] = Pj[:, 1:] - Pj[:, :-1]
    return torch.cat([Pj, V * vel_scale, Hj], -1).permute(0, 3, 1, 2).contiguous()


class BloqueGCN(nn.Module):
    def __init__(self, ci, co, A, stride=1, p=0.1, kt=9):
        super().__init__()
        K, V, _ = A.shape
        self.register_buffer("A", torch.from_numpy(A))
        self.B = nn.Parameter(torch.zeros_like(self.A))             # adyacencia aprendida (2s-AGCN)
        self.gcn = nn.Conv2d(ci, co * K, 1)
        self.bn1 = nn.BatchNorm2d(co)
        self.tcn = nn.Sequential(nn.Conv2d(co, co, (kt, 1), (stride, 1), (kt // 2, 0)), nn.BatchNorm2d(co), nn.Dropout(p))
        self.res = (lambda x: x) if (ci == co and stride == 1) else nn.Sequential(nn.Conv2d(ci, co, 1, (stride, 1)), nn.BatchNorm2d(co))
        self.K, self.co = K, co
    def forward(self, x):                                          # (B,C,T,V)
        B_, _, T, V = x.shape
        h = self.gcn(x).view(B_, self.K, self.co, T, V)
        h = torch.einsum("bkctv,kvw->bctw", h, self.A + self.B)
        h = F.relu(self.bn1(h))
        return F.relu(self.tcn(h) + self.res(x))


class STGCN(nn.Module):
    def __init__(self, n_in, n_cls, anchos=(64, 64, 128, 128, 256), p=0.1, dropout=0.4):
        super().__init__()
        A = adyacencia(); V = A.shape[1]
        self.bn0 = nn.BatchNorm1d(n_in * V)
        capas, ci = [], n_in
        for i, co in enumerate(anchos):
            stride = 2 if (i > 0 and co != anchos[i - 1]) else 1
            capas.append(BloqueGCN(ci, co, A, stride, p)); ci = co
        self.cuerpo = nn.Sequential(*capas)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(ci, n_cls))
    def forward(self, x):                                          # (B,C,T,V)
        B_, C, T, V = x.shape
        x = self.bn0(x.permute(0, 1, 3, 2).reshape(B_, C * V, T)).view(B_, C, V, T).permute(0, 1, 3, 2)
        x = self.cuerpo(x)
        return self.head(x.mean((-1, -2)))


# ---------------------------------------------------------------- Transformer y BiGRU sobre fotogramas
class TransformerSeq(nn.Module):
    def __init__(self, n_in, n_cls, d=128, capas=3, cabezas=4, p=0.2, dropout=0.4, T=48):
        super().__init__()
        self.bn0 = nn.BatchNorm1d(n_in)
        self.proj = nn.Sequential(nn.Linear(n_in, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(p))
        self.pos = nn.Parameter(torch.zeros(1, T + 1, d)); nn.init.trunc_normal_(self.pos, std=0.02)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        capa = nn.TransformerEncoderLayer(d, cabezas, 2 * d, p, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(capa, capas)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, n_cls))
    def forward(self, x):                                          # (B,T,F)
        x = self.bn0(x.transpose(1, 2)).transpose(1, 2)
        x = self.proj(x)
        x = torch.cat([self.cls.expand(len(x), -1, -1), x], 1) + self.pos[:, :x.shape[1] + 1]
        return self.head(self.norm(self.enc(x)[:, 0]))


class BiGRU(nn.Module):
    def __init__(self, n_in, n_cls, d=128, p=0.2, dropout=0.4):
        super().__init__()
        self.bn0 = nn.BatchNorm1d(n_in)
        self.proj = nn.Sequential(nn.Linear(n_in, d), nn.GELU(), nn.Dropout(p))
        self.gru = nn.GRU(d, d, 2, batch_first=True, bidirectional=True, dropout=p)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(4 * d, n_cls))
    def forward(self, x):
        x = self.proj(self.bn0(x.transpose(1, 2)).transpose(1, 2))
        h, _ = self.gru(x)
        return self.head(torch.cat([h.mean(1), h.amax(1)], 1))


# ---------------------------------------------------------------- entrenamiento
DEF = dict(modelo="c1", epocas=200, lote=32, lr=2e-3, wd=5e-2, suav=0.1, mixup=0.0,
           espejo=0.5, rot=0.25, escala=0.15, aniso=0.1, shift=0.1, jitter=0.01, tiempo=0.15, curva=0.5,
           drop_mano=0.2, c=128, bloques=3, k=5, p=0.2, dropout=0.4, ema=0.0, tta=0, sel="final")


def particion(X, y, seed):
    X_trv, X_te, y_trv, y_te = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
    X_tr, X_va, y_tr, y_va = train_test_split(X_trv, y_trv, test_size=comun.VAL_SIZE, random_state=seed, stratify=y_trv)
    return X_tr, y_tr, X_va, y_va, X_te, y_te


def construir(cfg, n_cls):
    m = cfg["modelo"]
    if m == "c1o":                                                 # Conv1D original de src/
        from entrenar_conv1d import Conv1DModelo
        return Conv1DModelo(n_cls, (48, 630 if cfg.get("f630") else 225), dropout=cfg["dropout"])
    if m == "c2o":                                                 # Conv2D original de src/ (TSSI 9 canales)
        from entrenar_conv2d import Conv2DModelo
        return Conv2DModelo(n_cls, (48, 109, 9), dropout=cfg["dropout"])
    if m == "c1":
        return Conv1DV2(630, n_cls, cfg["c"], cfg["bloques"], cfg["k"], cfg["p"], cfg["dropout"])
    if m == "gcn":
        return STGCN(9, n_cls, tuple(cfg.get("anchos", (64, 64, 128, 128, 256))), cfg["p"], cfg["dropout"])
    if m == "tr":
        return TransformerSeq(630, n_cls, cfg.get("d", 128), cfg.get("capas", 3), 4, cfg["p"], cfg["dropout"])
    if m == "gru":
        return BiGRU(630, n_cls, cfg.get("d", 128), cfg["p"], cfg["dropout"])
    return Conv2DV2(12, n_cls, tuple(cfg.get("anchos", (32, 64, 128))), cfg["p"], cfg["dropout"])


def feats(cfg, P):
    m = cfg["modelo"]
    if m == "c1o":
        return features_frame(P) if cfg.get("f630") else P.reshape(P.shape[0], P.shape[1], -1)
    if m == "c2o":
        return features_tssi(P)[:, :9].permute(0, 2, 3, 1).contiguous()   # (B,T,109,9) pos, vel, mano
    if m in ("c1", "tr", "gru"):
        return features_frame(P)
    if m == "gcn":
        return features_gcn(P)
    return features_tssi(P)


def evaluar(model, cfg, P, tta=0):
    model.eval()
    with torch.no_grad():
        out = F.softmax(model(feats(cfg, P)), 1)
        if tta:
            Pm = P[:, :, PERM].clone(); Pm[..., 0] *= -1
            out = out + F.softmax(model(feats(cfg, Pm)), 1)
    return out


def preprocesar(X_crudo, interpolar=True):
    X = comun.normalizar(X_crudo)
    faltas = []
    for ini, fin in ((132, 195), (195, 258)):
        falta = (X_crudo[:, :, ini:fin] == 0).all(-1)
        X[:, :, ini:fin][falta] = 0.0
        faltas.append(falta)
    if interpolar:
        X, _ = comun.interpolar_manos(X, faltas)
    return X


EXCLUIR = set(comun.SEÑAS_USAR)


def datos_vocab(vocab):
    """Carga las señas de vocab desde X_pre.npy (todas las glosas extraídas)."""
    Xc = np.load(os.path.join(comun.DATA, "X_pre.npy")); yg = np.load(os.path.join(comun.DATA, "y_pre.npy"))
    m = np.isin(yg, vocab)
    clases = sorted(vocab)
    return preprocesar(Xc[m].astype("float32")), np.array([clases.index(g) for g in yg[m]]), clases


def datos_pre(min_n=8):
    D = comun.DATA
    Xc = np.load(os.path.join(D, "X_pre.npy")); yp = np.load(os.path.join(D, "y_pre.npy"))
    import re
    def choca(g):
        return any(t in EXCLUIR for t in re.split(r"[-_ ]+", g)) or g in EXCLUIR
    ok = np.array([not choca(g) for g in yp])
    Xc, yp = Xc[ok], yp[ok]
    from collections import Counter
    c = Counter(yp)
    ok = np.array([c[g] >= min_n for g in yp])
    Xc, yp = Xc[ok], yp[ok]
    clases = sorted(set(yp)); idx = {g: i for i, g in enumerate(clases)}
    X = preprocesar(Xc.astype("float32"))
    return X, np.array([idx[g] for g in yp]), clases


def preentrenar(cfg, ruta, verbose=True):
    global ORDEN
    ORDEN = orden_tssi()
    X, y, clases = datos_pre(cfg.get("pre_min", 8))
    print(f"Preentrenamiento: {X.shape} | {len(clases)} glosas", flush=True)
    c2 = {**cfg, "epocas": cfg.get("pre_epocas", 100), "pre": None, "sel": "final"}
    rng = np.random.RandomState(0); perm = rng.permutation(len(y)); nva = len(y) // 10
    P = torch.from_numpy(a_puntos(X[perm[nva:]])).to(DEV); yt = torch.from_numpy(y[perm[nva:]]).long().to(DEV)
    Pva = torch.from_numpy(a_puntos(X[perm[:nva]])).to(DEV); yva = y[perm[:nva]]
    comun.fijar_semilla(0); torch.backends.cudnn.deterministic = False; torch.backends.cudnn.benchmark = True
    model = construir(c2, len(clases)).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=c2["lr"], weight_decay=c2["wd"])
    pasos = c2["epocas"] * math.ceil(len(P) / 64)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=c2["lr"], total_steps=pasos, pct_start=0.1)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    for ep in range(c2["epocas"]):
        model.train()
        o = torch.randperm(len(P), device=DEV)
        for i in range(0, len(o), 64):
            b = o[i:i + 64]
            if len(b) < 2: continue
            loss = crit(model(feats(c2, aumentar(P[b], c2))), yt[b])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if verbose and (ep + 1) % 20 == 0:
            av = (evaluar(model, c2, Pva).argmax(1).cpu().numpy() == yva).mean()
            print(f"  pre ep {ep+1} val {av:.3f}", flush=True)
    sd = {k: v for k, v in model.state_dict().items() if not k.startswith("head")}
    torch.save(sd, ruta)
    return sd


def correr(X, y, seed, cfg, verbose=False):
    global ORDEN
    ORDEN = orden_tssi()
    n_cls = int(y.max()) + 1
    X_tr, y_tr, X_va, y_va, X_te, y_te = particion(X, y, seed)
    Ptr = torch.from_numpy(a_puntos(X_tr)).to(DEV); ytr = torch.from_numpy(y_tr).long().to(DEV)
    Pva = torch.from_numpy(a_puntos(X_va)).to(DEV); Pte = torch.from_numpy(a_puntos(X_te)).to(DEV)
    comun.fijar_semilla(seed + 1000 * cfg.get("init_off", 0))
    torch.backends.cudnn.deterministic = False; torch.backends.cudnn.benchmark = True
    model = construir(cfg, n_cls).to(DEV)
    if cfg.get("pre"):
        faltan = model.load_state_dict(torch.load(cfg["pre"]), strict=False)
        assert all(k.startswith("head") for k in faltan.missing_keys), faltan
    n_par = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    pasos = cfg["epocas"] * math.ceil(len(Ptr) / cfg["lote"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=pasos, pct_start=0.1)
    ema = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(cfg["ema"])) if cfg["ema"] else None
    crit = nn.CrossEntropyLoss(label_smoothing=cfg["suav"])
    mejor = (-1, None)
    for ep in range(cfg["epocas"]):
        model.train()
        orden = torch.randperm(len(Ptr), device=DEV)
        for i in range(0, len(orden), cfg["lote"]):
            b = orden[i:i + cfg["lote"]]
            if len(b) < 2: continue
            P = aumentar(Ptr[b], cfg)
            xb = feats(cfg, P); yb = ytr[b]
            if cfg["mixup"] > 0:
                lam = np.random.beta(cfg["mixup"], cfg["mixup"])
                perm = torch.randperm(len(b), device=DEV)
                xb = lam * xb + (1 - lam) * xb[perm]
                out = model(xb)
                loss = lam * crit(out, yb) + (1 - lam) * crit(out, yb[perm])
            else:
                loss = crit(model(xb), yb)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            if ema is not None: ema.update_parameters(model)
        if cfg["sel"] == "val" and ep >= cfg["epocas"] // 2:
            m_eval = model if ema is None else ema.module
            acc_va = (evaluar(m_eval, cfg, Pva).argmax(1).cpu().numpy() == y_va).mean()
            if acc_va >= mejor[0]:
                mejor = (acc_va, {k: v.clone() for k, v in m_eval.state_dict().items()})
        if verbose and (ep + 1) % 50 == 0:
            m_eval = model if ema is None else ema.module
            av = (evaluar(m_eval, cfg, Pva).argmax(1).cpu().numpy() == y_va).mean()
            print(f"  ep {ep+1} loss {loss.item():.3f} val {av:.3f}", flush=True)
    m_eval = model if ema is None else ema.module
    if ema is not None:
        torch.optim.swa_utils.update_bn(((feats(cfg, Ptr[i:i+256]),) for i in range(0, len(Ptr), 256)), ema)  # noqa
    if mejor[1] is not None:
        m_eval.load_state_dict(mejor[1])
    pv = evaluar(m_eval, cfg, Pva, cfg["tta"]).argmax(1).cpu().numpy()
    pt_prob = evaluar(m_eval, cfg, Pte, cfg["tta"]).cpu().numpy()
    pt = pt_prob.argmax(1)
    return dict(acc_val=float((pv == y_va).mean()), acc=float((pt == y_te).mean()),
                f1=float(f1_score(y_te, pt, average="macro")), params=n_par, prob=pt_prob, y_te=y_te, model=m_eval)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--semillas", type=int, nargs="+", default=[1])
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--nombre", default="exp")
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args()
    cfg = {**DEF, **json.loads(a.cfg)}
    if cfg.get("vocab"):
        EXCLUIR.clear(); EXCLUIR.update(cfg["vocab"])
    if cfg.get("pre") and not os.path.exists(cfg["pre"]):
        preentrenar(cfg, cfg["pre"])
    X, y, clases = datos_vocab(cfg["vocab"]) if cfg.get("vocab") else comun.cargar_datos()
    res = []
    for s in a.semillas:
        t = time.time()
        r = correr(X, y, s, cfg, a.v)
        if cfg.get("ens", 1) > 1:
            probs = [r["prob"]]
            for k in range(1, cfg["ens"]):
                probs.append(correr(X, y, s, {**cfg, "init_off": k})["prob"])
            pm = np.mean(probs, 0).argmax(1)
            r["acc"] = float((pm == r["y_te"]).mean()); r["f1"] = float(f1_score(r["y_te"], pm, average="macro"))
        res.append(r)
        print(f"[{a.nombre}] semilla {s}: val {r['acc_val']*100:.1f} | test {r['acc']*100:.1f} | f1 {r['f1']*100:.1f} | "
              f"params {r['params']:,} | {time.time()-t:.0f}s", flush=True)
    acc = np.array([r["acc"] for r in res]) * 100; va = np.array([r["acc_val"] for r in res]) * 100
    f1 = np.array([r["f1"] for r in res]) * 100
    linea = f"{a.nombre}\tval {va.mean():.1f}\ttest {acc.mean():.1f}±{acc.std():.1f}\tf1 {f1.mean():.1f}\t{json.dumps(json.loads(a.cfg))}"
    print("RESUMEN", linea)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "log.tsv"), "a", encoding="utf-8") as fh:
        fh.write(linea + "\n")
