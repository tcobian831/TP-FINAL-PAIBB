"""Parte 1.5 / 2 · Comparación de filtros de speckle y realce, sin entrenar ninguna red.

¿Qué le pasa a la imagen que ve la U-Net (256 px) con cada filtro? Se mide en una muestra de
train (los pacientes de validación y test no se tocan), con medidas sin referencia calculadas
sobre las ROIs expertas:
  - CNR y AUC cavidad-miocardio: separabilidad de las dos clases que delimita el borde.
    (CNR puede inflarse con transformaciones no lineales; AUC es invariante a cualquier
    transformación monótona global, así que sólo cambia si cambia la separabilidad real.)
  - contraste del borde endocárdico: gradiente en el borde / gradiente en el interior.
  - σ robusto y ENL (μ²/σ²) en la cavidad: cuánto speckle queda.
  - SSIM respecto de la imagen sin filtrar: cuánto se modifica la imagen (fidelidad).

Los parámetros de los filtros se derivan del ruido estimado en cada cuadro (σn = σ robusto en
la cavidad), como en la Clase III. Cada fila se compara de a pares con la imagen sin filtrar.

Salidas en resultados/parte2/:
  filtros_por_cuadro.csv, filtros_resumen.csv, fig_filtros_ejemplo.png, fig_filtros_metricas.png
y una fila por filtro y métrica en resultados/registro_experimentos.csv.

Uso:  pixi run comparar-filtros
"""

import json
import os
from concurrent.futures import ProcessPoolExecutor

import _path  # noqa: F401
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy import stats
from skimage.metrics import structural_similarity
from skimage.restoration import denoise_nl_means
from tqdm import tqdm

from camus import calidad, datos, preproceso, registro, rutas

CARPETA = "parte2"
SEMILLA = 42
N_PACIENTES = 50  # 200 cuadros de train

PARAMETROS = {
    "sin filtrar (bilineal)": {},
    "redimensionado por área": {"interpolacion": "INTER_AREA"},
    "gaussiano": {"sigma": 1.0},
    "mediana": {"ventana": 5},
    "bilateral": {"d": 5, "sigma_color": "2·σn", "sigma_espacial": 1.5},
    "NLM": {"h": "0,8·σn", "parche": 5, "distancia": 6},
    "difusión anisotrópica": {"kappa": "2·σn", "iteraciones": 10, "gamma": 0.2, "g": "exp"},
    "CLAHE": {"clip_limit": 2.0, "grilla": [8, 8]},
    "NLM + CLAHE": {"h": "0,8·σn", "clip_limit": 2.0, "grilla": [8, 8]},
    # La configuración elegida para entrenar: misma función que preproceso.preparar("nlm_clahe").
    "NLM + CLAHE (σ fijo, elegido)": preproceso.parametros("nlm_clahe"),
}
METRICAS = {
    "auc_cav_mio": "AUC cavidad-miocardio",
    "cnr_cav_mio": "CNR cavidad-miocardio",
    "contraste_borde": "Contraste del borde",
    "cavidad_sigma_mad": "σ robusto en cavidad",
    "enl_cavidad": "ENL cavidad (μ²/σ²)",
    "ssim_vs_original": "SSIM vs sin filtrar",
}
COLORES = ["#888888", "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#7b61d1", "#c0392b",
           "#6b2d0f"]
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})


# ------------------------------------------------------------------ filtros
def difusion_anisotropica(img, kappa, iteraciones=10, gamma=0.2):
    """Perona-Malik con conductancia exponencial."""
    u = img.astype(float)
    for _ in range(iteraciones):
        n = np.roll(u, -1, 0) - u
        s = np.roll(u, 1, 0) - u
        e = np.roll(u, -1, 1) - u
        o = np.roll(u, 1, 1) - u
        u = u + gamma * sum(np.exp(-(d / kappa) ** 2) * d for d in (n, s, e, o))
    return u


def aplicar(nombre, img, sigma_n, original=None):
    """img: uint8 redimensionada bilineal. Devuelve uint8."""
    if nombre == "sin filtrar (bilineal)":
        return img
    if nombre == "redimensionado por área":
        return cv2.resize(original, img.shape[::-1], interpolation=cv2.INTER_AREA)
    if nombre == "gaussiano":
        salida = ndi.gaussian_filter(img.astype(float), 1.0)
    elif nombre == "mediana":
        salida = cv2.medianBlur(img, 5)
    elif nombre == "bilateral":
        salida = cv2.bilateralFilter(img, 5, 2 * sigma_n, 1.5)
    elif nombre in ("NLM", "NLM + CLAHE"):
        salida = denoise_nl_means(img / 255.0, h=0.8 * sigma_n / 255, sigma=sigma_n / 255, patch_size=5,
                                  patch_distance=6, fast_mode=True) * 255
        if nombre == "NLM + CLAHE":
            salida = preproceso.clahe(np.clip(salida, 0, 255).astype(np.uint8))
    elif nombre == "difusión anisotrópica":
        salida = difusion_anisotropica(img, kappa=2 * sigma_n)
    elif nombre == "CLAHE":
        salida = preproceso.clahe(img)
    elif nombre == "NLM + CLAHE (σ fijo, elegido)":
        salida = preproceso.realzar(img, preproceso.parametros("nlm_clahe"))
    else:
        raise ValueError(nombre)
    return np.clip(np.rint(salida), 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ medición
def medir(img, mascara, sector, referencia):
    rois = calidad.rois_expertas(mascara, sector, erosion_px=1)
    cav = img[rois["cavidad"]].astype(float)
    return {
        "auc_cav_mio": calidad.auc_separacion(img, rois["cavidad"], rois["miocardio"]),
        "cnr_cav_mio": calidad.cnr(img, rois["cavidad"], rois["miocardio"]),
        "contraste_borde": calidad.contraste_borde(img, mascara == datos.CAVIDAD, sector),
        "cavidad_sigma_mad": calidad.sigma_mad(cav),
        "enl_cavidad": float(cav.mean() ** 2 / max(cav.var(), 1e-6)),
        "ssim_vs_original": float(structural_similarity(referencia, img, data_range=255)),
    }


def _procesar(args):
    particion, paciente, vista, fase = args
    imagen, mascara = datos.cargar_cuadro(particion, paciente, vista, fase)
    t = preproceso.calcular_transformacion(*imagen.shape)
    img = preproceso.redimensionar(imagen, t, cv2.INTER_LINEAR)
    msk = preproceso.redimensionar(mascara, t, cv2.INTER_NEAREST)
    sector = preproceso.redimensionar(calidad.mascara_sector(imagen).astype(np.uint8), t,
                                      cv2.INTER_NEAREST).astype(bool)
    img = np.where(sector, img, 0).astype(np.uint8)  # referencia con el mismo enmascarado que las salidas
    rois = calidad.rois_expertas(msk, sector, erosion_px=1)
    sigma_n = max(calidad.sigma_mad(img[rois["cavidad"]]), 1.0)
    filas = []
    for nombre in PARAMETROS:
        salida = aplicar(nombre, img, sigma_n, original=imagen)
        salida = np.where(sector, salida, 0).astype(np.uint8)  # fuera del sector no hay imagen
        filas.append({"patient_id": paciente, "view": vista, "phase": fase, "filtro": nombre,
                      "sigma_n": sigma_n, **medir(salida, msk, sector, img)})
    return filas


def muestra_train():
    metadatos = datos.leer_metadatos("train")
    rng = np.random.default_rng(SEMILLA)
    pacientes = rng.choice(sorted(metadatos["patient_id"].unique()), N_PACIENTES, replace=False)
    sel = metadatos[metadatos["patient_id"].isin(pacientes)]
    return [("train", r.patient_id, r.view, r.phase) for r in sel.itertuples()], sel


# ------------------------------------------------------------------ resumen y figuras
def resumir(tabla):
    base = tabla[tabla["filtro"] == "sin filtrar (bilineal)"].set_index(["patient_id", "view", "phase"])
    filas = []
    for nombre in PARAMETROS:
        sub = tabla[tabla["filtro"] == nombre].set_index(["patient_id", "view", "phase"])
        fila = {"filtro": nombre, "parametros": json.dumps(PARAMETROS[nombre], ensure_ascii=False), "n": len(sub)}
        for m in METRICAS:
            dif = (sub[m] - base.loc[sub.index, m]).dropna()
            fila[f"{m}_mediana"] = round(float(sub[m].median()), 4)
            fila[f"{m}_delta_mediana"] = round(float(dif.median()), 4)
            fila[f"{m}_mejora_pct"] = round(float(100 * (dif > 0).mean()), 1)
            if nombre != "sin filtrar (bilineal)" and (dif != 0).any():
                fila[f"{m}_wilcoxon_p"] = float(stats.wilcoxon(dif).pvalue)
        filas.append(fila)
    return pd.DataFrame(filas)


def figura_metricas(tabla, ruta):
    base = tabla[tabla["filtro"] == "sin filtrar (bilineal)"].set_index(["patient_id", "view", "phase"])
    nombres = [n for n in PARAMETROS if n != "sin filtrar (bilineal)"]
    metricas = ["auc_cav_mio", "cnr_cav_mio", "contraste_borde", "ssim_vs_original"]
    fig, ejes = plt.subplots(1, len(metricas), figsize=(14, 3.8), sharey=True)
    for ax, m in zip(ejes, metricas):
        difs = []
        for nombre in nombres:
            sub = tabla[tabla["filtro"] == nombre].set_index(["patient_id", "view", "phase"])
            difs.append((sub[m] - base.loc[sub.index, m]).dropna() if m != "ssim_vs_original" else sub[m])
        cajas = ax.boxplot(difs, vert=False, widths=0.6, patch_artist=True, showfliers=False,
                           medianprops={"color": "black"})
        for caja, color in zip(cajas["boxes"], COLORES[1:]):
            caja.set_facecolor(color)
            caja.set_alpha(0.55)
        if m != "ssim_vs_original":
            ax.axvline(0, color="#555555", linewidth=0.8)
            ax.set_title(f"Δ {METRICAS[m]}\n(filtrado − sin filtrar, por cuadro)", fontsize=8)
        else:
            ax.set_title("SSIM respecto de sin filtrar\n(1 = imagen sin cambios)", fontsize=8)
        ax.grid(axis="x", color="#e6e6e6", linewidth=0.6)
    ejes[0].set_yticks(range(1, len(nombres) + 1), nombres)
    ejes[0].invert_yaxis()
    fig.suptitle(f"Filtros y realce a 256 px · {tabla[['patient_id', 'view', 'phase']].drop_duplicates().shape[0]}"
                 f" cuadros de train ({N_PACIENTES} pacientes)", fontsize=9)
    fig.tight_layout()
    fig.savefig(ruta, dpi=200)
    plt.close(fig)


def figura_ejemplo(ruta):
    config = json.loads((rutas.CONFIG / "pacientes_desarrollo.json").read_text(encoding="utf-8"))
    paciente = config["pacientes"]["Medium"]
    imagen, mascara = datos.cargar_cuadro("train", paciente, "4CH", "ED")
    t = preproceso.calcular_transformacion(*imagen.shape)
    img = preproceso.redimensionar(imagen, t, cv2.INTER_LINEAR)
    msk = preproceso.redimensionar(mascara, t, cv2.INTER_NEAREST)
    sector = preproceso.redimensionar(calidad.mascara_sector(imagen).astype(np.uint8), t,
                                      cv2.INTER_NEAREST).astype(bool)
    sigma_n = max(calidad.sigma_mad(img[calidad.rois_expertas(msk, sector, 1)["cavidad"]]), 1.0)
    filas, columnas = np.nonzero(ndi.binary_dilation(msk > 0, iterations=12))
    recorte = (slice(filas.min(), filas.max()), slice(columnas.min(), columnas.max()))
    fig, ejes = plt.subplots(2, 6, figsize=(15.5, 5.6))
    for ax in ejes.ravel():
        ax.axis("off")
    for ax, nombre in zip(ejes.ravel(), PARAMETROS):
        salida = np.where(sector, aplicar(nombre, img, sigma_n, original=imagen), 0)
        ax.imshow(salida[recorte], cmap="gray", vmin=0, vmax=255)
        ax.set_title(nombre, fontsize=8)
        ax.axis("off")
    ax = ejes.ravel()[-1]
    ax.imshow(img[recorte], cmap="gray", vmin=0, vmax=255)
    ax.contour((msk == datos.CAVIDAD)[recorte], levels=[0.5], colors="#257de0", linewidths=1)
    ax.set_title("sin filtrar + cavidad experta", fontsize=8)
    ax.axis("off")
    fig.suptitle(f"{paciente} 4CH ED (calidad Medium) a 256 px · σn estimado = {sigma_n:.1f}", fontsize=9)
    fig.tight_layout()
    fig.savefig(ruta, dpi=170)
    plt.close(fig)


def main():
    tareas, _ = muestra_train()
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 1)) as pool:
        filas = [f for lote in tqdm(pool.map(_procesar, tareas, chunksize=4), total=len(tareas)) for f in lote]
    tabla = pd.DataFrame(filas)
    tabla.to_csv(rutas.resultados(CARPETA, "filtros_por_cuadro.csv"), index=False)

    resumen = resumir(tabla)
    resumen.to_csv(rutas.resultados(CARPETA, "filtros_resumen.csv"), index=False)
    columnas = ["filtro"] + [f"{m}_{s}" for m in ("auc_cav_mio", "cnr_cav_mio", "contraste_borde")
                             for s in ("mediana", "delta_mediana", "mejora_pct")] + ["ssim_vs_original_mediana"]
    print(resumen[columnas].to_string(index=False))

    for fila in resumen.itertuples():
        registro.registrar(
            parte="2", analisis="comparacion de filtros y realce (sin entrenamiento)", metodo=fila.filtro,
            parametros=PARAMETROS[fila.filtro], conjunto=f"train, {N_PACIENTES} pacientes (semilla {SEMILLA}), 256 px",
            n=fila.n, estadistico="mediana",
            metricas={m: getattr(fila, f"{m}_mediana") for m in METRICAS})

    figura_metricas(tabla, rutas.resultados(CARPETA, "fig_filtros_metricas.png"))
    figura_ejemplo(rutas.resultados(CARPETA, "fig_filtros_ejemplo.png"))
    print(f"Resultados en {rutas.resultados(CARPETA).relative_to(rutas.RAIZ)}")


if __name__ == "__main__":
    main()
