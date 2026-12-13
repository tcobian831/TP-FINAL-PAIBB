"""Cruce de la calidad de imagen (Parte 1.5) con la segmentación y la FE (Partes 3 a 5).

Preguntas:
  A. ¿Las imágenes de peor calidad se segmentan peor?  Dice por cuadro vs medidas de ruido
     (contraste del borde endocárdico, AUC y CNR cavidad-miocardio, σ en la cavidad) y vs la
     etiqueta Good / Medium / Poor de CAMUS.  Test (modelo elegido, base) y, como réplica, validación.
  B. ¿Los pacientes de peor calidad tienen más error de FE?  |error de FE| (ambas fases
     automáticas, sólo ED, sólo ES) vs el contraste de borde medio de los cuadros que intervienen.
     Test, pacientes con las cuatro FE válidas (44).
  C. ¿NLM + CLAHE ayuda en las imágenes difíciles aunque no mejore el promedio?  Diferencia pareada
     de Dice (nlm_clahe − base) por cuadro en validación, según la calidad y el contraste de borde.

Los 4 cuadros de un paciente no son independientes: los intervalos de confianza de las correlaciones
se obtienen remuestreando pacientes (bootstrap por paciente, 5000 repeticiones).

Uso:  pixi run cruce-calidad
Salidas en resultados/parte5_calidad/: correlaciones.csv, por_calidad.csv, nlm_vs_base.csv y figuras.
"""

import _path  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from camus import registro, rutas

CARPETA = "parte5_calidad"
SEMILLA = 42
N_BOOT = 5000
ORDEN_CALIDAD = ("Good", "Medium", "Poor")
COLOR_CALIDAD = {"Good": "#257de0", "Medium": "#f47230", "Poor": "#00b894"}
MEDIDAS = {
    "contraste_borde": "Contraste del borde endocárdico",
    "auc_cav_mio": "AUC cavidad vs miocardio",
    "cnr_cav_mio": "CNR cavidad-miocardio",
    "cavidad_sigma_mad": "σ robusto en cavidad",
}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


# ------------------------------------------------------------------ datos
def ruido():
    t = pd.read_csv(rutas.RESULTADOS / "parte1_5" / "ruido_por_cuadro.csv")
    return t[["particion", "archivo", *MEDIDAS]]


def cuadros(particion):
    ruta = (rutas.RESULTADOS / "parte5" / "cuadros.csv" if particion == "test"
            else rutas.RESULTADOS / "parte4" / "validacion" / "cuadros.csv")
    t = pd.read_csv(ruta)[["particion", "archivo", "patient_id", "view", "phase", "config", "image_quality", "dice"]]
    return t.merge(ruido(), on=["particion", "archivo"], how="left", validate="1:1")


# ------------------------------------------------------------------ estadística
def spearman_bootstrap(tabla, x, y, grupo="patient_id", n=N_BOOT, semilla=SEMILLA):
    """ρ de Spearman con IC 95 % remuestreando grupos (pacientes) completos."""
    tabla = tabla[[grupo, x, y]].dropna()
    rho = stats.spearmanr(tabla[x], tabla[y]).statistic
    ids = tabla[grupo].unique()
    por_id = {i: g for i, g in tabla.groupby(grupo)}
    rng = np.random.default_rng(semilla)
    valores = []
    for _ in range(n):
        muestra = pd.concat([por_id[i] for i in rng.choice(ids, len(ids), replace=True)])
        valores.append(stats.spearmanr(muestra[x], muestra[y]).statistic)
    q = np.nanpercentile(valores, [2.5, 97.5])
    return float(rho), float(q[0]), float(q[1]), len(tabla), len(ids)


# ------------------------------------------------------------------ A. cuadros
def analisis_cuadros():
    filas, por_calidad = [], []
    for particion in ("test", "validation"):
        t = cuadros(particion)
        for m, nombre in MEDIDAS.items():
            rho, lo, hi, n, npac = spearman_bootstrap(t, m, "dice")
            filas.append({"analisis": "A. Dice por cuadro", "conjunto": particion, "x": m, "x_nombre": nombre,
                          "y": "dice", "rho": rho, "ic95_inf": lo, "ic95_sup": hi, "n": n, "pacientes": npac})
        grupos = [t.loc[t["image_quality"] == q, "dice"] for q in ORDEN_CALIDAD]
        kw = stats.kruskal(*grupos)
        for q, g in zip(ORDEN_CALIDAD, grupos):
            por_calidad.append({"conjunto": particion, "calidad": q, "n": len(g), "dice_media": g.mean(),
                                "dice_mediana": g.median(), "dice_desvio": g.std(), "kruskal_p": kw.pvalue})
    return pd.DataFrame(filas), pd.DataFrame(por_calidad)


# ------------------------------------------------------------------ B. pacientes
def analisis_pacientes():
    t = cuadros("test")
    p = pd.read_csv(rutas.RESULTADOS / "parte5" / "pacientes.csv")
    p = p[p["valido"].astype(bool)]
    contraste = t.groupby(["patient_id", "phase"])["contraste_borde"].mean().unstack()
    contraste["ambas"] = t.groupby("patient_id")["contraste_borde"].mean()
    p = p.join(contraste, on="patient_id")
    filas = []
    for error, columna_x in (("error_ambas", "ambas"), ("error_ED", "ED"), ("error_ES", "ES")):
        p["abs_" + error] = p[error].abs()
        p["_g"] = p["patient_id"]
        rho, lo, hi, n, _ = spearman_bootstrap(p, columna_x, "abs_" + error, grupo="_g")
        filas.append({"analisis": "B. |error de FE| por paciente", "conjunto": "test",
                      "x": f"contraste_borde medio ({columna_x})", "x_nombre": f"Contraste de borde medio, cuadros {columna_x}",
                      "y": "|" + error + "| (pp)", "rho": rho, "ic95_inf": lo, "ic95_sup": hi, "n": n, "pacientes": n})
    # error de FE según el peor nivel de calidad del paciente
    rango = {q: i for i, q in enumerate(ORDEN_CALIDAD)}
    peor = t.groupby("patient_id")["image_quality"].agg(lambda s: max(s, key=rango.get))
    p = p.join(peor.rename("calidad_peor"), on="patient_id")
    return pd.DataFrame(filas), p


# ------------------------------------------------------------------ C. nlm_clahe vs base
def analisis_preproceso():
    d = pd.read_csv(rutas.RESULTADOS / "parte3" / "dice_validacion.csv")
    ancho = d.pivot_table(index=["particion", "archivo", "patient_id"], columns="config", values="dice").reset_index()
    ancho["delta"] = ancho["nlm_clahe"] - ancho["base"]
    meta = cuadros("validation")[["archivo", "image_quality", *MEDIDAS]]
    ancho = ancho.merge(meta, on="archivo", validate="1:1")
    ancho["tercil_contraste"] = pd.qcut(ancho["contraste_borde"], 3, labels=["bajo", "medio", "alto"])
    filas = []
    for columna, niveles in (("image_quality", ORDEN_CALIDAD), ("tercil_contraste", ["bajo", "medio", "alto"]), (None, ["todos"])):
        for nivel in niveles:
            g = ancho if columna is None else ancho[ancho[columna] == nivel]
            filas.append({"agrupado_por": columna or "todo", "grupo": nivel, "n": len(g),
                          "dice_base": g["base"].mean(), "dice_nlm_clahe": g["nlm_clahe"].mean(),
                          "delta_media": g["delta"].mean(), "delta_mediana": g["delta"].median(),
                          "pct_mejora": 100 * (g["delta"] > 0).mean(),
                          "wilcoxon_p": stats.wilcoxon(g["delta"]).pvalue if len(g) > 5 else np.nan})
    rho, lo, hi, n, npac = spearman_bootstrap(ancho, "contraste_borde", "delta")
    corr = {"analisis": "C. Δ Dice (nlm_clahe − base)", "conjunto": "validation", "x": "contraste_borde",
            "x_nombre": MEDIDAS["contraste_borde"], "y": "delta_dice", "rho": rho, "ic95_inf": lo,
            "ic95_sup": hi, "n": n, "pacientes": npac}
    return pd.DataFrame(filas), corr, ancho


# ------------------------------------------------------------------ figuras
def figura_dice(ruta):
    fig, ejes = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.6, 1]})
    t = cuadros("test")
    ax = ejes[0]
    for q in ORDEN_CALIDAD:
        s = t[t["image_quality"] == q]
        ax.scatter(s["contraste_borde"], s["dice"], s=16, color=COLOR_CALIDAD[q], edgecolors="white",
                   linewidths=0.4, label=f"{q} (n={len(s)})")
    rho, lo, hi, *_ = spearman_bootstrap(t, "contraste_borde", "dice")
    ax.set_xlabel("Contraste del borde endocárdico (Parte 1.5)")
    ax.set_ylabel("Dice U-Net (base)")
    ax.set_title(f"Test, 200 cuadros · ρ de Spearman {rho:.2f} [IC 95 % {lo:.2f}, {hi:.2f}]", fontsize=9)
    ax.legend(frameon=False, fontsize=8, title="Calidad CAMUS", title_fontsize=8)
    ax.grid(color="#e6e6e6", linewidth=0.6)
    ax = ejes[1]
    datos_q = [t.loc[t["image_quality"] == q, "dice"] for q in ORDEN_CALIDAD]
    cajas = ax.boxplot(datos_q, widths=0.55, patch_artist=True, showfliers=False, medianprops={"color": "black"})
    for caja, q in zip(cajas["boxes"], ORDEN_CALIDAD):
        caja.set_facecolor(COLOR_CALIDAD[q])
        caja.set_alpha(0.55)
    ax.set_xticks(range(1, 4), ORDEN_CALIDAD)
    ax.set_ylabel("Dice")
    ax.set_title(f"Dice por calidad · Kruskal-Wallis p = {stats.kruskal(*datos_q).pvalue:.1e}", fontsize=9)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
    fig.tight_layout()
    fig.savefig(ruta, dpi=200)
    plt.close(fig)


def figura_fe(p, ruta):
    fig, ejes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
    for ax, (error, x, titulo) in zip(ejes, (("error_ambas", "ambas", "Ambas fases automáticas"),
                                             ("error_ED", "ED", "Sólo ED automática"),
                                             ("error_ES", "ES", "Sólo ES automática"))):
        for q in ORDEN_CALIDAD:
            s = p[p["calidad_peor"] == q]
            ax.scatter(s[x], s[error].abs(), s=22, color=COLOR_CALIDAD[q], edgecolors="white", linewidths=0.4,
                       label=f"peor vista {q} (n={len(s)})")
        p["_g"] = p["patient_id"]
        rho, lo, hi, n, _ = spearman_bootstrap(p, x, "abs_" + error, grupo="_g")
        ax.set_title(f"{titulo}\nρ {rho:.2f} [{lo:.2f}, {hi:.2f}], n = {n}", fontsize=9)
        ax.set_xlabel(f"Contraste de borde medio ({'4 cuadros' if x == 'ambas' else 'cuadros ' + x})")
        ax.grid(color="#e6e6e6", linewidth=0.6)
    ejes[0].set_ylabel("|Error de FE| (pp)")
    ejes[0].legend(frameon=False, fontsize=7)
    fig.suptitle("Test · pacientes con las cuatro FE válidas (altura por fase)", fontsize=9)
    fig.tight_layout()
    fig.savefig(ruta, dpi=200)
    plt.close(fig)


def figura_preproceso(ancho, ruta):
    fig, ejes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
    for ax, (columna, niveles, titulo) in zip(ejes, (
            ("image_quality", ORDEN_CALIDAD, "Según la calidad CAMUS"),
            ("tercil_contraste", ["bajo", "medio", "alto"], "Según el contraste del borde (terciles)"))):
        datos_g = [ancho.loc[ancho[columna] == g, "delta"] for g in niveles]
        cajas = ax.boxplot(datos_g, widths=0.55, patch_artist=True, showfliers=False, medianprops={"color": "black"})
        for caja in cajas["boxes"]:
            caja.set_facecolor("#7b61d1")
            caja.set_alpha(0.45)
        ax.axhline(0, color="#555555", linewidth=0.8)
        ax.set_xticks(range(1, len(niveles) + 1), [f"{g}\n(n={len(d)})" for g, d in zip(niveles, datos_g)])
        ax.set_title(titulo, fontsize=9)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
    ejes[0].set_ylabel("Δ Dice (nlm_clahe − base)")
    fig.suptitle("Validación · 200 cuadros · diferencia pareada por cuadro (>0: NLM + CLAHE segmenta mejor)",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(ruta, dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    corr_a, por_calidad = analisis_cuadros()
    corr_b, pacientes = analisis_pacientes()
    nlm, corr_c, ancho = analisis_preproceso()
    correlaciones = pd.concat([corr_a, corr_b, pd.DataFrame([corr_c])], ignore_index=True)

    correlaciones.round(4).to_csv(rutas.resultados(CARPETA, "correlaciones.csv"), index=False)
    por_calidad.round(4).to_csv(rutas.resultados(CARPETA, "por_calidad.csv"), index=False)
    nlm.round(4).to_csv(rutas.resultados(CARPETA, "nlm_vs_base.csv"), index=False)
    columnas = ["patient_id", "calidad_peor", "ambas", "ED", "ES", "error_ambas", "error_ED", "error_ES"]
    pacientes[columnas].rename(columns={"ambas": "contraste_medio", "ED": "contraste_ED", "ES": "contraste_ES"}) \
        .round(4).to_csv(rutas.resultados(CARPETA, "pacientes_test.csv"), index=False)

    pd.set_option("display.width", 200)
    print(correlaciones[["analisis", "conjunto", "x", "y", "rho", "ic95_inf", "ic95_sup", "n"]].round(3).to_string(index=False))
    print()
    print(por_calidad.round(4).to_string(index=False))
    print()
    print(nlm.round(4).to_string(index=False))

    for fila in correlaciones.itertuples():
        registro.registrar(
            parte="5b", analisis="cruce calidad de imagen vs segmentacion y FE", metodo="Spearman + bootstrap por paciente",
            parametros={"x": fila.x, "y": fila.y, "n_boot": N_BOOT, "semilla": SEMILLA},
            conjunto=f"{fila.conjunto} ({fila.analisis})", n=int(fila.n), estadistico="rho",
            metricas={"rho": fila.rho, "ic95_inf": fila.ic95_inf, "ic95_sup": fila.ic95_sup})

    figura_dice(rutas.resultados(CARPETA, "fig_dice_calidad.png"))
    figura_fe(pacientes, rutas.resultados(CARPETA, "fig_error_fe_contraste.png"))
    figura_preproceso(ancho, rutas.resultados(CARPETA, "fig_nlm_vs_base.png"))
    print(f"\nResultados en {rutas.resultados(CARPETA).relative_to(rutas.RAIZ)}")


if __name__ == "__main__":
    main()
