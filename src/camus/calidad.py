"""Parte 1.5 · Diagnóstico de calidad, ruido y speckle en las ecografías (Clases II-IV).

Idea central: las máscaras expertas definen ROIs anatómicas sin dibujar nada a mano.
  - cavidad (1): sangre, la región más homogénea y oscura;
  - miocardio (2): tejido, más brillante.
Las ROIs se intersectan con el sector (abanico) de adquisición y se erosionan unos píxeles para
no mezclar el borde. Todo lo que está fuera del sector vale exactamente 0 y no es imagen.

Funciones:
  mascara_sector            el abanico de adquisición (imagen > 0, cerrado y rellenado)
  rois_expertas             ROIs de cavidad y miocardio dentro del sector
  estadisticas_roi          media, desvío, mediana, sigma robusto (MAD), asimetría, curtosis
  cnr / auc_separacion      contraste y separabilidad cavidad-miocardio
  relacion_media_desvio     desvío local en función de la media local (aditivo vs multiplicativo)
  sigma_wavelet             sigma por MAD de la subbanda HH1 (Donoho), sólo dentro del sector
  sigma_diferencias         sigma por diferencias entre vecinos
  longitud_correlacion      tamaño del grano de speckle (autocorrelación del residuo)
  contraste_borde           gradiente sobre el borde endocárdico respecto del interior de la cavidad
  diagnosticar_cuadro       todo lo anterior para un par imagen-máscara
"""

import numpy as np
import pywt
from scipy import ndimage as ndi
from scipy import stats

from . import datos


# ------------------------------------------------------------------ sector y ROIs
def mascara_sector(imagen):
    """Sector de adquisición: píxeles > 0, cerrado, sin huecos y en un único componente."""
    sector = ndi.binary_closing(imagen > 0, np.ones((5, 5), bool), iterations=2)
    sector = ndi.binary_fill_holes(sector)
    etiquetas, n = ndi.label(sector)
    if n > 1:
        sector = etiquetas == (np.argmax(np.bincount(etiquetas.ravel())[1:]) + 1)
    return sector


def rois_expertas(mascara, sector, erosion_px=3):
    """ROIs de cavidad y miocardio dentro del sector, erosionadas para evitar el borde."""
    estructura = ndi.generate_binary_structure(2, 1)
    sector_int = ndi.binary_erosion(sector, estructura, iterations=erosion_px)
    rois = {}
    for nombre, etiqueta in (("cavidad", datos.CAVIDAD), ("miocardio", datos.MIOCARDIO)):
        region = ndi.binary_erosion(mascara == etiqueta, estructura, iterations=erosion_px)
        rois[nombre] = region & sector_int
    return rois


def fraccion_fuera_sector(mascara, sector):
    """Fracción de cada etiqueta que cae fuera del sector (el experto extrapoló la anatomía)."""
    return {e: float(((mascara == e) & ~sector).sum() / max((mascara == e).sum(), 1))
            for e in (datos.CAVIDAD, datos.MIOCARDIO, datos.AURICULA)}


# ------------------------------------------------------------------ estadística de ROIs
def sigma_mad(valores):
    """Desvío robusto: 1,4826 · mediana(|x − mediana|)."""
    valores = np.asarray(valores, float)
    return float(1.4826 * np.median(np.abs(valores - np.median(valores))))


def estadisticas_roi(imagen, roi):
    v = imagen[roi].astype(float)
    if v.size < 10:
        return {k: np.nan for k in ("n", "media", "desvio", "mediana", "sigma_mad", "asimetria", "curtosis")}
    return {
        "n": int(v.size),
        "media": float(v.mean()),
        "desvio": float(v.std(ddof=1)),
        "mediana": float(np.median(v)),
        "sigma_mad": sigma_mad(v),
        "asimetria": float(stats.skew(v)),
        "curtosis": float(stats.kurtosis(v)),
    }


def cnr(imagen, roi_a, roi_b):
    """CNR = |μa − μb| / sqrt(σa² + σb²)."""
    a, b = imagen[roi_a].astype(float), imagen[roi_b].astype(float)
    if a.size < 10 or b.size < 10:
        return np.nan
    return float(abs(a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) + b.var(ddof=1)))


def auc_separacion(imagen, roi_menor, roi_mayor, max_muestras=20000, semilla=0):
    """AUC de la intensidad para separar dos ROIs (0,5 = indistinguibles, 1 = separadas).

    Es la probabilidad de que un píxel de `roi_mayor` (miocardio) sea más brillante que uno de
    `roi_menor` (cavidad). Mide separabilidad sin elegir un umbral.
    """
    rng = np.random.default_rng(semilla)
    a, b = imagen[roi_menor].astype(float), imagen[roi_mayor].astype(float)
    if a.size < 10 or b.size < 10:
        return np.nan
    if a.size > max_muestras:
        a = rng.choice(a, max_muestras, replace=False)
    if b.size > max_muestras:
        b = rng.choice(b, max_muestras, replace=False)
    u = stats.mannwhitneyu(b, a, alternative="two-sided").statistic
    return float(u / (a.size * b.size))


# ------------------------------------------------------------------ modelo de ruido
def media_desvio_locales(imagen, sector, ventana=7):
    """Media y desvío locales en ventanas totalmente contenidas en el sector."""
    img = imagen.astype(float)
    media = ndi.uniform_filter(img, ventana)
    media2 = ndi.uniform_filter(img ** 2, ventana)
    desvio = np.sqrt(np.clip(media2 - media ** 2, 0, None))
    interior = ndi.binary_erosion(sector, np.ones((ventana, ventana), bool))
    return media[interior], desvio[interior]


def relacion_media_desvio(imagen, sector, ventana=7, n_bins=12):
    """Ajuste desvío_local = a + b · media_local por bins de media (cuantiles).

    Aditivo: b ≈ 0 (el desvío no depende del brillo). Multiplicativo (speckle en amplitud):
    desvío proporcional a la media (a ≈ 0, b > 0). En B-mode con compresión logarítmica el
    speckle se vuelve aproximadamente aditivo, salvo cerca de 0 y de 255 por el recorte.
    """
    media, desvio = media_desvio_locales(imagen, sector, ventana)
    if media.size < 100:
        return {"pendiente": np.nan, "ordenada": np.nan, "spearman": np.nan, "cv_mediano": np.nan}
    bordes = np.unique(np.quantile(media, np.linspace(0, 1, n_bins + 1)))
    idx = np.clip(np.digitize(media, bordes[1:-1]), 0, len(bordes) - 2)
    m_bin = np.array([np.median(media[idx == i]) for i in range(len(bordes) - 1) if (idx == i).any()])
    d_bin = np.array([np.median(desvio[idx == i]) for i in range(len(bordes) - 1) if (idx == i).any()])
    pendiente, ordenada = np.polyfit(m_bin, d_bin, 1)
    validos = media > 5
    return {
        "pendiente": float(pendiente),
        "ordenada": float(ordenada),
        "spearman": float(stats.spearmanr(m_bin, d_bin).statistic),
        "cv_mediano": float(np.median(desvio[validos] / media[validos])),
    }


def sigma_wavelet(imagen, sector, wavelet="db2"):
    """σ = mediana(|HH1|) / 0,6745 sobre los coeficientes cuyo soporte cae dentro del sector."""
    _, (_, _, hh) = pywt.dwt2(imagen.astype(float), wavelet)
    interior = ndi.binary_erosion(sector, np.ones((7, 7), bool))
    mascara = interior[::2, ::2][: hh.shape[0], : hh.shape[1]]
    hh = hh[: mascara.shape[0], : mascara.shape[1]]
    valores = hh[mascara]
    return float(np.median(np.abs(valores)) / 0.6745) if valores.size else np.nan


def sigma_diferencias(imagen, sector):
    """σ por diferencias horizontales entre vecinos: MAD(Δ) · 1,4826 / √2."""
    img = imagen.astype(float)
    dif = img[:, 1:] - img[:, :-1]
    interior = ndi.binary_erosion(sector, np.ones((3, 3), bool))
    valores = dif[interior[:, 1:] & interior[:, :-1]]
    return sigma_mad(valores) / np.sqrt(2) if valores.size else np.nan


def autocorrelacion_residuo(imagen, sector, sigma_fondo=6.0, max_lag=15):
    """Autocorrelación normalizada del residuo (imagen − media local) dentro del sector.

    Ruido blanco: cae a 0 en el primer desplazamiento. Speckle: decae en varios píxeles
    (el grano tiene el tamaño de la celda de resolución del ecógrafo).
    """
    img = imagen.astype(float)
    interior = ndi.binary_erosion(sector, np.ones((9, 9), bool)).astype(float)
    peso = ndi.gaussian_filter(interior, sigma_fondo)
    media = ndi.gaussian_filter(img * interior, sigma_fondo) / np.maximum(peso, 1e-6)
    residuo = (img - media) * interior
    forma = [2 * s for s in img.shape]
    f_res = np.fft.rfft2(residuo, forma)
    f_msk = np.fft.rfft2(interior, forma)
    num = np.fft.irfft2(f_res * np.conj(f_res), forma)
    den = np.fft.irfft2(f_msk * np.conj(f_msk), forma)
    acf = num / np.maximum(den, 1)
    acf = acf / acf[0, 0]
    lags = np.arange(max_lag + 1)
    return lags, acf[0, lags], acf[lags, 0]  # (lags, a lo largo de x/columnas, a lo largo de y/filas)


def longitud_correlacion(imagen, sector, umbral=0.5):
    """Desplazamiento (px, interpolado) donde la autocorrelación cae debajo de `umbral`, en x e y."""
    lags, acf_x, acf_y = autocorrelacion_residuo(imagen, sector)

    def cruce(acf):
        debajo = np.nonzero(acf < umbral)[0]
        if not debajo.size:
            return np.nan
        i = debajo[0]
        return float(lags[i - 1] + (acf[i - 1] - umbral) / (acf[i - 1] - acf[i]))

    return cruce(acf_x), cruce(acf_y)


# ------------------------------------------------------------------ bordes
def contraste_borde(imagen, cavidad, sector, sigma=1.0):
    """Gradiente medio sobre el borde endocárdico / gradiente medio en el interior de la cavidad.

    Cuánto se destaca el borde que hay que segmentar respecto de las fluctuaciones del speckle.
    Un filtro que suaviza el ruido sin borrar el borde lo aumenta.
    """
    img = ndi.gaussian_filter(imagen.astype(float), sigma)
    grad = np.hypot(ndi.sobel(img, 0), ndi.sobel(img, 1))
    estructura = ndi.generate_binary_structure(2, 1)
    interior_sector = ndi.binary_erosion(sector, estructura, iterations=4)
    borde = (cavidad ^ ndi.binary_erosion(cavidad, estructura)) & interior_sector
    interior = ndi.binary_erosion(cavidad, estructura, iterations=5) & interior_sector
    if borde.sum() < 10 or interior.sum() < 10:
        return np.nan
    return float(grad[borde].mean() / max(grad[interior].mean(), 1e-6))


# ------------------------------------------------------------------ todo junto
def diagnosticar_cuadro(imagen, mascara, sector=None, espaciado_mm=None):
    """Diccionario plano con todas las medidas de calidad y ruido de un cuadro."""
    if sector is None:
        sector = mascara_sector(imagen)
    rois = rois_expertas(mascara, sector)
    resultado = {"fraccion_sector": float(sector.mean())}
    for nombre, roi in rois.items():
        for clave, valor in estadisticas_roi(imagen, roi).items():
            resultado[f"{nombre}_{clave}"] = valor
    resultado["snr_miocardio"] = resultado["miocardio_media"] / resultado["miocardio_desvio"]
    resultado["cnr_cav_mio"] = cnr(imagen, rois["cavidad"], rois["miocardio"])
    resultado["auc_cav_mio"] = auc_separacion(imagen, rois["cavidad"], rois["miocardio"])
    resultado["contraste_borde"] = contraste_borde(imagen, mascara == datos.CAVIDAD, sector)
    resultado.update({f"ruido_{k}": v for k, v in relacion_media_desvio(imagen, sector).items()})
    resultado["sigma_wavelet"] = sigma_wavelet(imagen, sector)
    resultado["sigma_diferencias"] = sigma_diferencias(imagen, sector)
    lx, ly = longitud_correlacion(imagen, sector)
    resultado["correlacion_x_px"], resultado["correlacion_y_px"] = lx, ly
    if espaciado_mm:
        resultado["correlacion_x_mm"], resultado["correlacion_y_mm"] = lx * espaciado_mm, ly * espaciado_mm
    for etiqueta, fraccion in fraccion_fuera_sector(mascara, sector).items():
        resultado[f"fuera_sector_{etiqueta}"] = fraccion
    return resultado
