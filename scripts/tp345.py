"""Punto de entrada local. Ejecutar desde la raíz con pixi run python scripts/tp345.py."""

import _path
import sys, json, zipfile, hashlib, subprocess
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd, numpy as np, torch
from camus import datos, rutas, entradas, preproceso, registro, estudio, red, simpson
from tqdm import tqdm

R = rutas.RAIZ
D = rutas.DATOS
M = rutas.MODELOS
A, B, C = [rutas.resultados("parte" + s) for s in "345"]
configs = ["base", "nlm_clahe"]


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=True), encoding="utf8")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def csv(df, path):
    df.to_csv(path, index=False, encoding="utf8")


def log(n, metodo, hp, split, count, metrics):
    registro.registrar(
        str(n),
        {3: "segmentacion", 4: "Simpson", 5: "efecto por fase"}[n],
        metodo,
        hp,
        split,
        metricas=metrics,
        n=int(count),
        estadistico="según métrica",
    )


def empaquetar():
    paths = (
        list((R / "src/camus").glob("*.py"))
        + list(rutas.CONFIG.glob("*.json"))
        + [R / "scripts" / s for s in ["_path.py", "entrenar345.py"]]
    )
    for c in configs:
        for s in ("train", "validation"):
            if not entradas.esta_al_dia(c, s):
                raise ValueError("Falta preparar " + c + " " + s)
            paths.append(entradas.ruta(c, s))
    paths.extend(sorted((rutas.MASCARAS / "validation").glob("*.png")))
    if len(list((rutas.MASCARAS / "validation").glob("*.png"))) != 200:
        raise ValueError("Faltan máscaras de validación")
    with zipfile.ZipFile(D / "colab345.zip", "w", zipfile.ZIP_DEFLATED) as z:
        manifest = {}
        for p in paths:
            dest = (
                "data/" + p.relative_to(D).as_posix()
                if p.is_relative_to(D)
                else p.relative_to(R).as_posix()
            )
            z.write(p, dest)
            manifest[dest] = estudio.sha(p)
        txt = json.dumps(manifest, sort_keys=True)
        z.writestr("paquete.txt", txt)
    (D / "paquete.txt").write_text(txt, encoding="utf8")
    print(D / "colab345.zip", estudio.sha(D / "paquete.txt"))


def dibujo(qs, pid, dest, o="exp"):
    fig, ax = plt.subplots(2, 2, figsize=(10, 9))
    for a, k in zip(ax.flat, sorted(qs)):
        q = qs[k]
        a.imshow(q["imagen"], cmap="gray")
        a.contour(q[o], [0.5], colors="cyan", linewidths=0.9)
        g = q["geo_" + o]
        if g:
            for seg in g["cortes"]:
                a.plot(*(seg / g["escala"]).T, color="gold", lw=0.7)
            for key, color in [("eje", "red"), ("cierre", "lime")]:
                a.plot(*(g[key] / g["escala"]).T, color=color, lw=2)
        a.set_title(" ".join(k) + " · " + q["estado_" + o])
        a.axis("off")
    fig.suptitle(pid + " · " + o + " | eje rojo · base verde · 20 diámetros amarillos")
    fig.tight_layout()
    fig.savefig(dest / f"{pid}_{o}.png", dpi=125)
    plt.close(fig)


def desarrollo():
    meta = datos.leer_metadatos("train")
    pids = read(rutas.CONFIG / "pacientes_desarrollo.json")["pacientes"].values()
    filas = []
    for pid in tqdm(datos.pacientes("train", meta)):
        f, _, q = estudio.paciente("train", pid, meta=meta)
        filas.append(f)
        if pid in pids:
            dibujo(q, pid, B)
    df = pd.DataFrame(filas)
    csv(df, B / "expertos_train.csv")
    res = []
    for pref in ("", "comun_"):
        x = df[pref + "dif_publicada"].dropna()
        res.append(
            dict(
                metodo=pref or "por_fase",
                n=len(x),
                fallos=len(df) - len(x),
                sesgo_pp=x.mean(),
                mae_pp=x.abs().mean(),
            )
        )
        log(
            4,
            pref or "por_fase",
            {"discos": 20},
            "train",
            len(x),
            {"sesgo_pp": x.mean(), "mae_pp": x.abs().mean()},
        )
    print(pd.DataFrame(res))
    csv(pd.DataFrame(res), B / "control.csv")


def validar():
    M.mkdir(exist_ok=True)
    with zipfile.ZipFile(D / "pesos345.zip") as z:
        for c in configs:
            for ext in ["pt", "json", "csv", "png"]:
                name = c + "." + ext
                (M if ext in ("json", "pt") else A).joinpath(name).write_bytes(
                    z.read(name)
                )
        for name in ("piloto.png", "versiones.txt"):
            (A / name).write_bytes(z.read(name))
    filas = []
    res = []
    for c in configs:
        hp = read(M / f"{c}.json")
        if (
            hp["config"] != c
            or hp["paquete"] != estudio.sha(D / "paquete.txt")
            or hp["epocas"] != 30
        ):
            raise ValueError("Corrida incompatible")
        hp["sha256"] = estudio.sha(M / f"{c}.pt")
        m, _ = estudio.cargar(hp)
        d = entradas.cargar(c, "validation")
        with torch.inference_mode():
            for i, name in enumerate(tqdm(d["archivo"])):
                gt = datos.leer_png(rutas.mascara("validation", name)) == 1
                x = torch.from_numpy(d["x"][i])[None, None].float() / 255
                prob = preproceso.restaurar_probabilidad(
                    m(x).sigmoid()[0, 0].numpy(), entradas.transformacion(d, i)
                )
                for t in [0.5, 0.4, 0.6]:
                    for mayor in (False, True):
                        filas.append(
                            dict(
                                particion="validation",
                                archivo=name,
                                config=c,
                                patient_id=d["patient_id"][i],
                                view=d["view"][i],
                                phase=d["phase"][i],
                                modelo=hp["sha256"][:12],
                                umbral=t,
                                mayor=mayor,
                                dice=preproceso.dice(red.binaria(prob, t, mayor), gt),
                            )
                        )
        df = pd.DataFrame(filas)
        df = df[df.config == c]
        for (t, mayor), g in df.groupby(["umbral", "mayor"]):
            cfg = dict(
                **hp, umbral=float(t), mayor=bool(mayor), dice_val=float(g.dice.mean())
            )
            res.append(cfg)
            log(
                3, c, cfg, "validation", len(g), {"dice": (g.dice.mean(), g.dice.std())}
            )
    csv(pd.DataFrame(filas), A / "barrido_cuadros.csv")
    csv(pd.DataFrame(res), A / "comparacion.csv")

    def elegir(rows):
        best = max(r["dice_val"] for r in rows)
        return min(
            (r for r in rows if r["dice_val"] >= best - 0.001),
            key=lambda r: (
                r["config"] != "base",
                r["mayor"],
                r["umbral"] != 0.5,
                -r["dice_val"],
            ),
        )

    win = elegir(res)
    elegidos = []
    for c in configs:
        cfg = (
            win if c == win["config"] else elegir([r for r in res if r["config"] == c])
        )
        write(M / f"{c}.json", cfg)
        df = pd.DataFrame(filas)
        elegidos.append(
            df[
                (df.config == c)
                & (df.umbral == cfg["umbral"])
                & (df.mayor == cfg["mayor"])
            ]
        )
    csv(pd.concat(elegidos), A / "dice_validacion.csv")
    write(M / "elegido.json", win)
    print(win)
    evaluar("validation")


def resumen(df, pref, dest):
    g = df[df[pref + "valido"]].copy()
    out = dict(total=len(df), pareados=len(g))
    for k in estudio.COMB:
        out["validos_" + k] = int(df[pref + "FE_" + k].notna().sum())
    if len(g):
        for k in ["ED", "ES", "ambas"] + ([] if pref else ["VFD", "VFS"]):
            x = g[pref + "error_" + k]
            out["sesgo_" + k] = float(x.mean())
            out["mae_" + k] = float(x.abs().mean())
        for k in ["ED", "ES", "empate"]:
            out["domina_" + k] = int((g[pref + "domina"] == k).sum())
        out["compensan"] = int(g[pref + "compensa"].sum())
        out["porcentaje_compensa"] = 100 * out["compensan"] / len(g)
        delta = g[pref + "delta_abs"].to_numpy()
        out["delta_abs_media"] = float(delta.mean())
        if len(g) > 1:
            boot = np.random.default_rng(42).choice(delta, (10000, len(g))).mean(1)
            out["IC95_inf"], out["IC95_sup"] = np.quantile(
                boot, [0.025, 0.975]
            ).tolist()
        fig, ax = plt.subplots(figsize=(8, 6))
        for val, marker in [(True, "D"), (False, "o")]:
            sub = g[g[pref + "compensa"] == val]
            im = ax.scatter(
                sub[pref + "error_ED"],
                sub[pref + "error_ES"],
                c=sub[pref + "error_ambas"],
                cmap="coolwarm",
                marker=marker,
                edgecolor="black",
                linewidth=0.5,
                label="Compensa" if val else "Sin compensación",
                s=50,
                vmin=-max(1, g[pref + "error_ambas"].abs().max()),
                vmax=max(1, g[pref + "error_ambas"].abs().max()),
            )
        ax.axhline(0, c="gray", lw=0.7)
        ax.axvline(0, c="gray", lw=0.7)
        ax.set(
            xlabel="Error de FE solo ED (pp)",
            ylabel="Error de FE solo ES (pp)",
            title=f"Errores por fase · {len(g)} pacientes pareados",
        )
        fig.colorbar(im, label="Error de FE ambas fases (pp)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(dest / (pref + "errores.png"), dpi=160)
        plt.close(fig)
    write(dest / (pref + "resumen.json"), out)
    return out


def evaluar(split):
    dest = B / "validacion" if split == "validation" else C
    dest.mkdir(exist_ok=True)
    m, cfg = estudio.cargar()
    meta = datos.leer_metadatos(split)
    ids = datos.pacientes(split, meta)
    if len(ids) != 50 or len(meta) != 200 or meta.archivo.nunique() != 200:
        raise ValueError("Partición incorrecta")
    pacientes = []
    cuadros = []
    for pid in tqdm(ids):
        f, rows, qs = estudio.paciente(split, pid, m, cfg, meta)
        pacientes.append(f)
        cuadros.extend(rows)
        if split == "validation" and pid in ids[:3]:
            dibujo(qs, pid, dest, "auto")
    df = pd.DataFrame(pacientes)
    d = pd.DataFrame(cuadros)
    ruido = pd.read_csv(rutas.RESULTADOS / "parte1_5/ruido_por_cuadro.csv")
    d = d.merge(
        ruido[
            [
                "particion",
                "archivo",
                "contraste_borde",
                "sigma_wavelet",
                "cavidad_sigma_mad",
            ]
        ],
        on=["particion", "archivo"],
        how="left",
        validate="1:1",
    )
    csv(d, dest / "cuadros.csv")
    csv(df, dest / "pacientes.csv")
    csv(
        d.groupby(["view", "phase"]).dice.agg(["count", "mean", "std"]).reset_index(),
        dest / "dice_vista_fase.csv",
    )
    csv(
        d.groupby("image_quality").dice.agg(["count", "mean", "std"]).reset_index(),
        dest / "dice_calidad.csv",
    )
    if split == "validation":
        sel = pd.read_csv(A / "dice_validacion.csv")
        ref = sel[sel.config == cfg["config"]].set_index("archivo").dice
        dif = (ref - d.set_index("archivo").dice).abs()
        if dif.isna().any() or dif.max() > 1e-6:
            raise ValueError("Difieren caché y widget")
    for pref in ("", "comun_"):
        out = resumen(df, pref, dest)
        print(pref, out)
        log(
            4 if split == "validation" else 5,
            pref or "por_fase",
            cfg,
            split,
            out["pareados"],
            out,
        )
    log(3, cfg["config"], cfg, split, len(d), {"dice": (d.dice.mean(), d.dice.std())})
    if split == "test":
        g = df[df.valido]
        if len(g):
            x = g.error_ambas.abs().mean()
            y = (g.error_VFD.abs().mean() + g.error_VFS.abs().mean()) / 2
            (C / "comparacion.md").write_text(
                f"En {len(g)}/50 casos pareados, la FE con ambas fases automáticas tuvo MAE de {x:.2f} pp. "
                f"El promedio de los MAE de VFD y VFS fue {y:.2f} mL. "
                "Leclerc et al. (2019, https://doi.org/10.1109/TMI.2019.2900516) informaron 5,6 pp y 9,5 mL. "
                "El TP usa una partición fija de 50 pacientes de prueba, segmentación binaria y Simpson con altura por fase "
                "frente a máscaras expertas recalculadas. La comparación es contextual. "
                "Revisar también comun_resumen.json, sus denominadores y la sensibilidad a la altura.",
                encoding="utf8",
            )
        txt = f"Vicky, terminé las partes 3–5. Elegí {cfg['config']} en validación (época {cfg['epoca']}, umbral {cfg['umbral']}, componente mayor {cfg['mayor']}). Dice de test {d.dice.mean():.4f}. "
        if len(g):
            txt += (
                f"Con altura por fase hay {len(g)}/50 casos pareados. MAE de FE en pp (ED, ES, ambas) = "
                + ", ".join(
                    f"{g['error_'+k].abs().mean():.2f}" for k in ["ED", "ES", "ambas"]
                )
                + f". Compensan {int(g.compensa.sum())}/{len(g)}. "
            )
            for label, sub, col in [
                ("Efecto por fase", g, "delta_abs"),
                ("Compensación", g[g.compensa == True], "error_ED"),
            ]:
                if len(sub):
                    txt += (
                        label
                        + ": "
                        + sub.loc[sub[col].abs().idxmax(), "patient_id"]
                        + ". "
                    )
        txt += "En resultados/parte5 están cuadros.csv, pacientes.csv y el análisis alternativo con altura común. Para Napari usá camus.estudio.cargar y paciente como en GUIA_345.md. Los pesos van en modelos/."
        (C / "para_Vicky.txt").write_text(txt, encoding="utf8")
        with zipfile.ZipFile(D / "para_Vicky345.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for p in [
                M / "elegido.json",
                M / "congelado.json",
                *[M / (c + ext) for c in configs for ext in (".pt", ".json")],
                R / "GUIA_345.md",
                registro.ruta_registro(),
                *list(A.rglob("*")),
                *list(B.rglob("*")),
                *list(C.rglob("*")),
            ]:
                if p.is_file():
                    z.write(p, p.relative_to(R))


def firma():
    paths = [
        M / "elegido.json",
        M / (read(M / "elegido.json")["config"] + ".pt"),
        R / "scripts/tp345.py",
        *[
            R / "src/camus" / name
            for name in [
                "red.py",
                "estudio.py",
                "simpson.py",
                "preproceso.py",
                "datos.py",
            ]
        ],
        rutas.CONFIG / "preproceso.json",
        B / "control.csv",
        B / "validacion/resumen.json",
    ]
    return {p.relative_to(R).as_posix(): estudio.sha(p) for p in paths}


def congelar():
    if not read(B / "validacion/resumen.json")["pareados"]:
        raise ValueError("Sin casos válidos en validación")
    write(M / "congelado.json", firma())


def prueba():
    if read(M / "congelado.json") != firma():
        raise ValueError("Cambios desde el cierre")
    if (C / "resumen.json").exists():
        raise ValueError("Test ya evaluado. No ajustar con test.")
    evaluar("test")


if __name__ == "__main__":
    torch.set_num_threads(min(4, torch.get_num_threads()))
    opciones = {
        "paquete": empaquetar,
        "desarrollo": desarrollo,
        "validar": validar,
        "congelar": congelar,
        "test": prueba,
    }
    if len(sys.argv) != 2 or sys.argv[1] not in opciones:
        sys.exit("Elegí " + ", ".join(opciones))
    opciones[sys.argv[1]]()
