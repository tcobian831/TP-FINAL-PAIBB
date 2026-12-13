"""Interfaz común de evaluación y Napari. No se estiman máscaras a partir del experto."""

import json, hashlib
import torch, numpy as np
from . import datos, rutas, entradas, preproceso, simpson, red

COMB = {
    "ref": ("exp", "exp"),
    "ED": ("auto", "exp"),
    "ES": ("exp", "auto"),
    "ambas": ("auto", "auto"),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cargar(cfg=None):
    if cfg is None:
        cfg = json.loads((rutas.MODELOS / "elegido.json").read_text())
    c = cfg["config"]
    path = rutas.MODELOS / f"{c}.pt"
    if entradas.huella(c) != cfg["huella"] or sha(path) != cfg["sha256"]:
        raise ValueError("Huella o pesos distintos")
    m = red.UNet()
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return m.eval(), cfg


def efectos(f):
    for k in ("ED", "ES", "ambas"):
        f["error_" + k] = f["FE_" + k] - f["FE_ref"]
    f["valido"] = all(np.isfinite(f["FE_" + k]) for k in COMB)
    a, b, c = [f["error_" + k] for k in ("ED", "ES", "ambas")]
    f["delta_abs"] = abs(a) - abs(b)
    f["domina"] = "NA"
    f["compensa"] = None
    if f["valido"]:
        f["domina"] = (
            "empate"
            if abs(f["delta_abs"]) < 1e-9
            else ("ED" if abs(a) > abs(b) else "ES")
        )
        f["compensa"] = bool(a * b < 0 and abs(c) < max(abs(a), abs(b)))
    return f


def paciente(particion, pid, modelo=None, cfg=None, meta=None):
    cuadros = datos.cargar_paciente(particion, pid, meta)
    origenes = ["exp"] if modelo is None else ["exp", "auto"]
    f = dict(
        patient_id=pid, particion=particion, config=cfg["config"] if cfg else "experto"
    )
    filas = []
    for (vista, fase), q in cuadros.items():
        r = q["fila"]
        f["ef_publicada"] = float(r.ef)
        q["exp"] = datos.cavidad(q["mascara"])
        fila = dict(
            particion=particion,
            archivo=r.archivo,
            patient_id=pid,
            view=vista,
            phase=fase,
            config=f["config"],
            image_quality=r.image_quality,
            cfg_phase_reliable=r.cfg_phase_reliable,
        )
        if modelo is not None:
            q["auto"] = red.predecir(modelo, q["imagen"], cfg)
            fila.update(
                dice=preproceso.dice(q["auto"], q["exp"]), modelo=cfg["sha256"][:12]
            )
        for o in origenes:
            try:
                g = simpson.geometria(q[o], r.spacing_x, r.spacing_y)
                q["geo_" + o] = g
                fila["L_" + o] = g["L"]
                fila["estado_" + o] = "ok"
            except ValueError as exc:
                q["geo_" + o] = None
                fila["estado_" + o] = str(exc)
            q["estado_" + o] = fila["estado_" + o]
        filas.append(fila)
    for o in origenes:
        for fase, n in [("ED", "VFD"), ("ES", "VFS")]:
            par = [cuadros[v, fase]["geo_" + o] for v in datos.VISTAS]
            key = n + "_" + o
            f[key] = f["L_" + key] = np.nan
            f["estado_" + key] = (
                " | ".join(
                    v + " " + cuadros[v, fase]["estado_" + o]
                    for v in datos.VISTAS
                    if cuadros[v, fase]["geo_" + o] is None
                )
                or "ok"
            )
            if all(g is not None for g in par):
                f[key] = simpson.volumen(*par)
                f["L_" + key] = max(g["L"] for g in par)
    for k, (a, b) in COMB.items():
        if modelo is None and k != "ref":
            continue
        d, s = "VFD_" + a, "VFS_" + b
        for comun in [False, True]:
            pref = "comun_" if comun else ""
            vd, vs = f[d], f[s]
            if comun and np.isfinite([vd, vs]).all():
                l1, l2 = f["L_" + d], f["L_" + s]
                vd *= max(l1, l2) / l1
                vs *= max(l1, l2) / l2
                f["comun_VFD_" + k] = vd
                f["comun_VFS_" + k] = vs
            try:
                f[pref + "FE_" + k] = simpson.fe(vd, vs)
                f[pref + "estado_" + k] = "ok"
            except ValueError as exc:
                f[pref + "FE_" + k] = np.nan
                f[pref + "estado_" + k] = " | ".join(
                    f["estado_" + t] for t in (d, s) if f["estado_" + t] != "ok"
                ) or str(exc)
    for pref in ("", "comun_"):
        f[pref + "dif_publicada"] = f[pref + "FE_ref"] - f["ef_publicada"]
    if modelo is not None:
        for n in ("VFD", "VFS"):
            f["error_" + n] = f[n + "_auto"] - f[n + "_exp"]
        efectos(f)
        extra = efectos({"FE_" + k: f["comun_FE_" + k] for k in COMB})
        f.update({"comun_" + k: v for k, v in extra.items()})
    return f, filas, cuadros
