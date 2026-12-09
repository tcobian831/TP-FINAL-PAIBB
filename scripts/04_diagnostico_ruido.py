"""Parte 1.5 · Diagnóstico de ruido, speckle y calidad en los 2000 cuadros.

Para cada cuadro (src/camus/calidad.py): estadísticas de cavidad y miocardio (ROIs de la máscara
experta dentro del sector), CNR y AUC cavidad-miocardio, contraste del borde endocárdico,
relación media-desvío local, sigma por wavelet y por diferencias, tamaño del grano de speckle
y fracción de cada etiqueta fuera del sector.

Las conclusiones (tablas y pruebas) se sacan con train + validation. Test se mide igual pero
sólo se guarda para cruzarlo en la Parte 5 con el error de Dice y FE; no se usa para decidir nada.

Salidas en resultados/parte1_5/:
  ruido_por_cuadro.csv        una fila por cuadro
  resumen_por_calidad.csv     mediana [Q1, Q3] por calidad (y por vista y fase)
  pruebas_calidad.csv         Kruskal-Wallis entre Good / Medium / Poor
  fig_modelo_ruido.png        histogramas, media-desvío local y autocorrelación (pacientes de desarrollo)
  fig_calidad.png             CNR, AUC y contraste de borde según la calidad del dataset
  fig_fuera_sector.png        casos con más cavidad fuera del sector

Uso:  pixi run diagnostico-ruido    (≈ 5 min con varios núcleos)
"""

import json
import os
from concurrent.futures import ProcessPoolExecutor

import _path  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from skimage import measure
from tqdm import tqdm

from camus import calidad, datos, registro, rutas

CARPETA = "parte1_5"
ORDEN_CALIDAD = ("Good", "Medium", "Poor")
COLOR_CALIDAD = {"Good": "#257de0", "Medium": "#f47230", "Poor": "#00b894"}
COLOR_ROI = {"cavidad": "#257de0", "miocardio": "#f47230"}
METRICAS_CLAVE = {
    "cnr_cav_mio": "CNR cavidad-miocardio",
    "auc_cav_mio": "AUC cavidad vs miocardio",
    "contraste_borde": "Contraste del borde endocárdico",
    "cavidad_sigma_mad": "σ robusto en cavidad (MAD)",
    "miocardio_media": "Media del miocardio",
    "cavidad_media": "Media de la cavidad",
    "correlacion_y_px": "Grano de speckle en y (px)",
    "correlacion_x_px": "Grano de speckle en x (px)",
}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def _diagnosticar(args):
    particion, archivo, paciente, vista, fase, espaciado = args
    imagen, mascara = datos.cargar_cuadro(particion, paciente, vista, fase)
    return {"particion": particion, "archivo": archivo,
            **calidad.diagnosticar_cuadro(imagen, mascara, espaciado_mm=espaciado)}


def medir_todo(metadatos):
    tareas = [(r.particion, r.archivo, r.patient_id, r.view, r.phase, r.spacing_x)
              for r in metadatos.itertuples()]
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 1)) as pool:
        filas = list(tqdm(pool.map(_diagnosticar, tareas, chunksize=8), total=len(tareas)))
    columnas = ["particion", "archivo", "patient_id", "view", "phase", "image_quality", "ef"]
    return metadatos[columnas].merge(pd.DataFrame(filas), on=["particion", "archivo"])


def _mediana_iqr(serie):
    q1, q2, q3 = np.nanpercentile(serie, [25, 50, 75])
    return f"{q2:.2f} [{q1:.2f}, {q3:.2f}]"


def resumir(tabla):
    desarrollo = tabla[tabla["particion"] != "test"]
    filas = []
    for agrupar in (["image_quality"], ["view"], ["phase"], ["view", "phase"]):
        for clave, grupo in desarrollo.groupby(agrupar):
            clave = clave if isinstance(clave, tuple) else (clave,)
            filas.append({"agrupado_por": "+".join(agrupar), "grupo": " ".join(map(str, clave)),
                          "n_cuadros": len(grupo),
                          **{m: _mediana_iqr(grupo[m]) for m in METRICAS_CLAVE}})
    filas.append({"agrupado_por": "todo", "grupo": "train+validation", "n_cuadros": len(desarrollo),
                  **{m: _mediana_iqr(desarrollo[m]) for m in METRICAS_CLAVE}})
    return pd.DataFrame(filas)


def pruebas(tabla):
    desarrollo = tabla[tabla["particion"] != "test"]
    filas = []
    for metrica, nombre in METRICAS_CLAVE.items():
        grupos = [desarrollo.loc[desarrollo["image_quality"] == q, metrica].dropna() for q in ORDEN_CALIDAD]
        h, p = stats.kruskal(*grupos)
        rho = stats.spearmanr(desarrollo["image_quality"].map({q: i for i, q in enumerate(ORDEN_CALIDAD)}),
                              desarrollo[metrica], nan_policy="omit")
        filas.append({"metrica": metrica, "descripcion": nombre,
                      **{f"mediana_{q}": round(float(g.median()), 3) for q, g in zip(ORDEN_CALIDAD, grupos)},
                      "kruskal_H": round(float(h), 2), "p_valor": float(p),
                      "spearman_con_peor_calidad": round(float(rho.statistic), 3)})
    return pd.DataFrame(filas)


def figura_modelo_ruido(ruta):
    config = json.loads((rutas.CONFIG / "pacientes_desarrollo.json").read_text(encoding="utf-8"))
    fig, ejes = plt.subplots(1, 4, figsize=(13, 3.2))
    # (a) ROIs sobre el paciente Good, 4CH ED
    paciente = config["pacientes"]["Good"]
    imagen, mascara = datos.cargar_cuadro("train", paciente, "4CH", "ED")
    sector = calidad.mascara_sector(imagen)
    rois = calidad.rois_expertas(mascara, sector)
    ax = ejes[0]
    ax.imshow(imagen, cmap="gray", vmin=0, vmax=255)
    for contorno in measure.find_contours(sector.astype(float), 0.5):
        ax.plot(contorno[:, 1], contorno[:, 0], color="white", linewidth=0.6, linestyle="--")
    for nombre, roi in rois.items():
        for contorno in measure.find_contours(roi.astype(float), 0.5):
            ax.plot(contorno[:, 1], contorno[:, 0], color=COLOR_ROI[nombre], linewidth=1)
    ax.set_title(f"(a) ROIs dentro del sector\n{paciente} 4CH ED", fontsize=9)
    ax.axis("off")
    # (b) histogramas de cavidad y miocardio
    ax = ejes[1]
    for nombre, roi in rois.items():
        ax.hist(imagen[roi], bins=np.arange(0, 257, 4), density=True, histtype="step", linewidth=1.8,
                color=COLOR_ROI[nombre], label=nombre)
    ax.set_xlabel("Intensidad")
    ax.set_ylabel("Densidad")
    ax.set_title("(b) Histogramas por ROI", fontsize=9)
    ax.legend(frameon=False)
    # (c) desvío local vs media local, tres pacientes
    ax = ejes[2]
    for q, p in config["pacientes"].items():
        img, _ = datos.cargar_cuadro("train", p, "4CH", "ED")
        media, desvio = calidad.media_desvio_locales(img, calidad.mascara_sector(img))
        bordes = np.arange(0, 256, 10)
        idx = np.digitize(media, bordes)
        x = [media[idx == i].mean() for i in np.unique(idx) if (idx == i).sum() > 200]
        y = [np.median(desvio[idx == i]) for i in np.unique(idx) if (idx == i).sum() > 200]
        ax.plot(x, y, marker="o", markersize=3, linewidth=1.5, color=COLOR_CALIDAD[q], label=f"{p} ({q})")
    ax.set_xlabel("Media local (ventana 7×7)")
    ax.set_ylabel("Desvío local (mediana)")
    ax.set_title("(c) Dependencia del ruido con la señal", fontsize=9)
    ax.legend(frameon=False, fontsize=7)
    # (d) autocorrelación del residuo vs ruido blanco
    ax = ejes[3]
    lags, acf_x, acf_y = calidad.autocorrelacion_residuo(imagen, sector)
    ax.plot(lags, acf_x, marker="o", markersize=3, color="#257de0", label="speckle, eje x")
    ax.plot(lags, acf_y, marker="s", markersize=3, color="#f47230", label="speckle, eje y")
    # Referencia de ruido blanco: los mismos valores del sector, desordenados al azar.
    rng = np.random.default_rng(0)
    img_blanco = np.zeros_like(imagen)
    img_blanco[sector] = rng.permuted(imagen[sector])
    _, acf_bx, _ = calidad.autocorrelacion_residuo(img_blanco, sector)
    ax.plot(lags, acf_bx, color="#888888", linestyle="--", label="mismos píxeles desordenados")
    ax.axhline(0.5, color="#cccccc", linewidth=0.8)
    ax.set_xlabel("Desplazamiento (px)")
    ax.set_ylabel("Autocorrelación del residuo")
    ax.set_title("(d) El speckle está correlacionado", fontsize=9)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(ruta, dpi=200)
    plt.close(fig)


def figura_calidad(tabla, ruta):
    desarrollo = tabla[tabla["particion"] != "test"]
    metricas = ["cnr_cav_mio", "auc_cav_mio", "contraste_borde", "cavidad_sigma_mad"]
    fig, ejes = plt.subplots(1, len(metricas), figsize=(12, 3.2))
    for ax, metrica in zip(ejes, metricas):
        datos_q = [desarrollo.loc[desarrollo["image_quality"] == q, metrica].dropna() for q in ORDEN_CALIDAD]
        cajas = ax.boxplot(datos_q, widths=0.55, patch_artist=True, showfliers=False,
                           medianprops={"color": "black", "linewidth": 1.2})
        for caja, q in zip(cajas["boxes"], ORDEN_CALIDAD):
            caja.set_facecolor(COLOR_CALIDAD[q])
            caja.set_alpha(0.55)
        ax.set_xticks(range(1, 4), [f"{q}\n(n={len(d)})" for q, d in zip(ORDEN_CALIDAD, datos_q)])
        p = stats.kruskal(*datos_q).pvalue
        ax.set_title(f"{METRICAS_CLAVE[metrica]}\nKruskal-Wallis p = {p:.1e}", fontsize=9)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
    fig.suptitle("Calidad declarada en CAMUS vs medidas objetivas (train + validation, un punto por cuadro)",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(ruta, dpi=200)
    plt.close(fig)


def figura_fuera_sector(tabla, ruta, n=3):
    peores = tabla[tabla["particion"] != "test"].nlargest(n, "fuera_sector_1")
    fig, ejes = plt.subplots(1, n, figsize=(4 * n, 3.6))
    for ax, fila in zip(np.atleast_1d(ejes), peores.itertuples()):
        imagen, mascara = datos.cargar_cuadro(fila.particion, fila.patient_id, fila.view, fila.phase)
        sector = calidad.mascara_sector(imagen)
        ax.imshow(imagen, cmap="gray", vmin=0, vmax=255)
        for valor, color in ((datos.MIOCARDIO, "#f47230"), (datos.CAVIDAD, "#257de0")):
            for contorno in measure.find_contours((mascara == valor).astype(float), 0.5):
                ax.plot(contorno[:, 1], contorno[:, 0], color=color, linewidth=1)
        fuera = np.ma.masked_where(~((mascara == datos.CAVIDAD) & ~sector), np.ones_like(imagen))
        ax.imshow(fuera, cmap=matplotlib.colors.ListedColormap(["#ffd400"]), alpha=0.9)
        ax.set_title(f"{fila.patient_id} {fila.view} {fila.phase} ({fila.image_quality})\n"
                     f"cavidad fuera del sector: {100 * fila.fuera_sector_1:.1f} %", fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def main():
    metadatos = datos.leer_metadatos()
    tabla = medir_todo(metadatos)
    tabla.to_csv(rutas.resultados(CARPETA, "ruido_por_cuadro.csv"), index=False)

    resumen = resumir(tabla)
    resumen.to_csv(rutas.resultados(CARPETA, "resumen_por_calidad.csv"), index=False)
    prueba = pruebas(tabla)
    prueba.to_csv(rutas.resultados(CARPETA, "pruebas_calidad.csv"), index=False)
    print(resumen[resumen["agrupado_por"].isin(["image_quality", "todo"])].T.to_string(header=False))
    print()
    print(prueba.to_string(index=False))

    desarrollo = tabla[tabla["particion"] != "test"]
    for q in (*ORDEN_CALIDAD, None):
        grupo = desarrollo if q is None else desarrollo[desarrollo["image_quality"] == q]
        registro.registrar(
            parte="1.5", analisis="diagnostico de ruido y calidad", metodo="ROIs expertas en el sector",
            parametros={"erosion_px": 3, "ventana_local": 7, "wavelet": "db2", "umbral_acf": 0.5},
            conjunto=f"train+validation | calidad {q or 'todas'}", n=len(grupo), estadistico="mediana",
            metricas={m: float(grupo[m].median()) for m in METRICAS_CLAVE})

    figura_modelo_ruido(rutas.resultados(CARPETA, "fig_modelo_ruido.png"))
    figura_calidad(tabla, rutas.resultados(CARPETA, "fig_calidad.png"))
    figura_fuera_sector(tabla, rutas.resultados(CARPETA, "fig_fuera_sector.png"))

    for e, nombre in ((1, "cavidad"), (2, "miocardio"), (3, "auricula")):
        col = tabla[f"fuera_sector_{e}"]
        print(f"{nombre}: {int((col > 0).sum())} cuadros con algo fuera del sector, "
              f"{int((col > 0.01).sum())} con más del 1 %, máximo {100 * col.max():.1f} %")
    print(f"Resultados en {rutas.resultados(CARPETA).relative_to(rutas.RAIZ)}")


if __name__ == "__main__":
    main()
