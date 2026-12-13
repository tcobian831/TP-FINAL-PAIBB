"""Simpson biplano para CAMUS ed_es. Coordenadas (x,y) en mm, ejes desde la base."""

import numpy as np
from skimage.measure import find_contours, approximate_polygon


def geometria(mask, sx, sy):
    escala = np.array([sx, sy], float)
    if not np.isfinite(escala).all() or min(escala) <= 0:
        raise ValueError("espaciado inválido")
    # Borde a medio píxel, incluso si toca el marco. El contorno externo mayor
    # define el VI para geometría. Las islas siguen penalizando el Dice crudo.
    curvas = find_contours(
        np.pad(np.asarray(mask, bool), 1),
        0.5,
        fully_connected="high",
        positive_orientation="low",
    )
    if not curvas:
        raise ValueError("máscara vacía")

    def area(p):
        y, x = p.T
        return abs(x[:-1] @ y[1:] - y[:-1] @ x[1:])

    p = (max(curvas, key=area)[:, ::-1] - 1) * escala
    ancho = np.ptp(p[:, 0])
    if ancho < 5 * max(escala):
        raise ValueError("contorno degenerado")
    # Abrir el polígono por la izquierda para evitar partir el cierre en dos.
    q = np.roll(p[:-1], -np.argmin(p[:-1, 0]), axis=0)
    r = approximate_polygon(np.vstack([q, q[0]]), max(1.6 * max(escala), 0.015 * ancho))
    a, b = r[:-1], r[1:]
    dx, dy = (b - a).T
    ok = ((a[:, 0] + b[:, 0]) / 2 > p[:, 0].min() + 0.70 * ancho) & (abs(dy) > abs(dx))
    if not ok.any():
        raise ValueError("cierre basal indeterminado")
    i = np.argmax(np.where(ok, abs(dy), -1))
    base = (a[i] + b[i]) / 2
    apex = p[np.argmax(np.linalg.norm(p - base, axis=1))]
    L = np.linalg.norm(apex - base)
    if not np.isfinite(L) or L <= 0 or apex[0] >= base[0]:
        raise ValueError("eje inválido")
    u = (apex - base) / L
    v = np.array([-u[1], u[0]])
    x, y = (p - base) @ u, (p - base) @ v
    cortes = []
    diam = []
    for j, z in enumerate((np.arange(20) + 0.5) * L / 20):
        k = np.flatnonzero((x[:-1] > z) != (x[1:] > z))
        t = np.sort(y[k] + (z - x[k]) * (y[k + 1] - y[k]) / (x[k + 1] - x[k]))
        if len(t) % 2:
            raise ValueError(f"corte {j+1} abierto")
        tramos = t.reshape(-1, 2)
        cruce = tramos[(tramos[:, 0] < 0) & (tramos[:, 1] > 0)]
        if len(cruce) != 1:
            raise ValueError(f"eje fuera en corte {j+1}")
        lo, hi = cruce[0]
        cortes.append(base + z * u + np.outer([lo, hi], v))
        diam.append(hi - lo)
    return dict(
        L=L,
        d=np.array(diam),
        eje=np.array([base, apex]),
        cortes=np.array(cortes),
        cierre=r[i : i + 2],
        escala=escala,
    )


def volumen(g2, g4):
    a, b = np.asarray(g2["d"]), np.asarray(g4["d"])
    if a.shape != (20,) or b.shape != (20,):
        raise ValueError("faltan diámetros")
    valores = np.r_[a, b, g2["L"], g4["L"]]
    if not np.isfinite(valores).all() or min(valores) <= 0:
        raise ValueError("geometría inválida")
    return float(np.pi / 4 * (a @ b) * max(g2["L"], g4["L"]) / 20 / 1000)


def fe(vfd, vfs):
    if not np.isfinite([vfd, vfs]).all() or min(vfd, vfs) <= 0:
        raise ValueError("volumen ausente o no positivo")
    if vfs >= vfd:
        raise ValueError("VFS >= VFD")
    return 100 * (1 - vfs / vfd)
