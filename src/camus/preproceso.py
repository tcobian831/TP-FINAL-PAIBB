"""Parte 2 · Preprocesamiento de entrada de la U-Net y su inversa.

Mismo código para entrenar (Colab), evaluar y el widget de Napari. No depende de torch:
devuelve arrays de numpy; el Dataset de PyTorch sólo los convierte a tensores.

    entrada = preparar(imagen, mascara, config="base")   # o "nlm_clahe"
    entrada["x"]            float32 (256, 256) en [0, 1]   -> red
    entrada["y"]            uint8 (256, 256) cavidad 0/1   -> pérdida
    entrada["transformacion"]  dict con tamaños y relleno   -> se guarda para la inversa

    prob_original = restaurar_probabilidad(prob_256, entrada["transformacion"])
    mascara_pred = prob_original >= umbral      # el umbral va DESPUÉS de invertir

Pasos (config/preproceso.json):
  1. Redimensionar sin deformar: el lado mayor queda en 256 px. Bilineal para la ecografía,
     vecino más cercano para la máscara.
  2. Realce opcional sobre el cuadro redimensionado, ANTES del relleno (para que el relleno negro
     no participe del histograma de los mosaicos del borde):
       "nlm_clahe": NLM con σ fijo (reduce el speckle) y después CLAHE  <- variante del experimento
       "clahe":     sólo CLAHE (descartada en la Parte 1.5/2, queda como referencia)
  3. Relleno negro centrado hasta 256 x 256.
  4. Intensidad / 255.
"""

import json

import cv2
import numpy as np

from . import datos, rutas

_CONFIG = None


def cargar_config():
    global _CONFIG
    if _CONFIG is None:
        _CONFIG = json.loads((rutas.CONFIG / "preproceso.json").read_text(encoding="utf-8"))
    return _CONFIG


def parametros(config="base"):
    """Parámetros de una configuración ('base' o 'clahe') o un dict ya armado."""
    if isinstance(config, dict):
        return config
    general = cargar_config()
    return {"tamano": general["tamano"], **general["configuraciones"][config]}


# ------------------------------------------------------------------ geometría
def calcular_transformacion(alto, ancho, tamano=256):
    """Tamaño redimensionado y relleno por lado para llevar (alto, ancho) a tamano x tamano."""
    escala = tamano / max(alto, ancho)
    alto_red = min(tamano, max(1, int(round(alto * escala))))
    ancho_red = min(tamano, max(1, int(round(ancho * escala))))
    arriba = (tamano - alto_red) // 2
    izquierda = (tamano - ancho_red) // 2
    return {
        "alto_original": int(alto), "ancho_original": int(ancho),
        "alto_redimensionado": alto_red, "ancho_redimensionado": ancho_red,
        "relleno_arriba": arriba, "relleno_abajo": tamano - alto_red - arriba,
        "relleno_izquierda": izquierda, "relleno_derecha": tamano - ancho_red - izquierda,
        "tamano": int(tamano), "escala": escala,
    }


def redimensionar(imagen, t, interpolacion=cv2.INTER_LINEAR):
    return cv2.resize(imagen, (t["ancho_redimensionado"], t["alto_redimensionado"]),
                      interpolation=interpolacion)


def rellenar(imagen, t, valor=0):
    return cv2.copyMakeBorder(imagen, t["relleno_arriba"], t["relleno_abajo"], t["relleno_izquierda"],
                              t["relleno_derecha"], cv2.BORDER_CONSTANT, value=valor)


def quitar_relleno(arreglo, t):
    a, i = t["relleno_arriba"], t["relleno_izquierda"]
    return arreglo[a:a + t["alto_redimensionado"], i:i + t["ancho_redimensionado"]]


# ------------------------------------------------------------------ intensidad
def clahe(imagen_uint8, clip_limit=2.0, grilla=(8, 8)):
    """CLAHE de OpenCV (clipLimit relativo al promedio del histograma de cada mosaico)."""
    return cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tuple(grilla)).apply(imagen_uint8)


def nlm(imagen_uint8, sigma, h_factor=0.8, parche=5, distancia=6):
    """Non-Local Means (skimage, modo rápido) con nivel de ruido σ en escala 0-255."""
    from skimage.restoration import denoise_nl_means

    salida = denoise_nl_means(imagen_uint8 / 255.0, h=h_factor * sigma / 255.0, sigma=sigma / 255.0,
                              patch_size=parche, patch_distance=distancia, fast_mode=True)
    return np.clip(np.rint(salida * 255.0), 0, 255).astype(np.uint8)


def realzar(imagen_uint8, p):
    realce = p.get("realce", "ninguno")
    if realce == "ninguno":
        return imagen_uint8
    if realce == "clahe":
        salida = clahe(imagen_uint8, p.get("clip_limit", 2.0), p.get("grilla", (8, 8)))
    elif realce == "nlm_clahe":
        filtrada = nlm(imagen_uint8, p["nlm_sigma"], p.get("nlm_h_factor", 0.8),
                       p.get("nlm_parche", 5), p.get("nlm_distancia", 6))
        salida = clahe(filtrada, p.get("clip_limit", 2.0), p.get("grilla", (8, 8)))
    else:
        raise ValueError(f"Realce desconocido: {realce}")
    # El realce lleva el fondo fuera del sector de 0 a valores pequeños, lo que crearía un escalón
    # artificial contra el relleno. En CAMUS el 0 sólo aparece fuera del sector: se conserva en 0.
    salida[imagen_uint8 == 0] = 0
    return salida


# ------------------------------------------------------------------ ida
def preparar(imagen, mascara=None, config="base"):
    """Imagen (y máscara) originales -> entrada de la red y transformación para invertir."""
    p = parametros(config)
    if imagen.ndim == 3:
        imagen = cv2.cvtColor(imagen, cv2.COLOR_RGB2GRAY)
    imagen = imagen.astype(np.uint8)
    t = calcular_transformacion(*imagen.shape, p["tamano"])
    reducida = realzar(redimensionar(imagen, t, cv2.INTER_LINEAR), p)
    salida = {"x": rellenar(reducida, t).astype(np.float32) / 255.0, "transformacion": t}
    if mascara is not None:
        binaria = datos.cavidad(mascara).astype(np.uint8)
        salida["y"] = rellenar(redimensionar(binaria, t, cv2.INTER_NEAREST), t)
    return salida


# ------------------------------------------------------------------ vuelta
def restaurar_probabilidad(probabilidad, t):
    """Probabilidades 256 x 256 (después de la sigmoide) -> grilla original, bilineal."""
    recorte = quitar_relleno(np.asarray(probabilidad, np.float32), t)
    return cv2.resize(recorte, (t["ancho_original"], t["alto_original"]), interpolation=cv2.INTER_LINEAR)


def restaurar_mascara(probabilidad, t, umbral=0.5):
    """Atajo: restaurar y umbralizar (el umbral se aplica en la grilla original)."""
    return restaurar_probabilidad(probabilidad, t) >= umbral


def dice(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    suma = a.sum() + b.sum()
    return 1.0 if suma == 0 else float(2 * (a & b).sum() / suma)


def dice_ida_y_vuelta(mascara, umbral=0.5, tamano=256):
    """Dice que se pierde sólo por remuestrear la máscara experta: original -> 256 -> original."""
    cavidad = datos.cavidad(mascara)
    entrada = preparar(np.zeros(mascara.shape, np.uint8), mascara, {"tamano": tamano, "realce": "ninguno"})
    restaurada = restaurar_mascara(entrada["y"].astype(np.float32), entrada["transformacion"], umbral)
    return dice(cavidad, restaurada)
