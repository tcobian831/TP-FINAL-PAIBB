"""Lectura de CAMUS ed_es exportado a PNG: metadatos, cuadros, máscaras y pacientes.

La clave de cada cuadro es (paciente, vista, fase). Cada paciente tiene cuatro cuadros:
2CH y 4CH, cada una en fin de diástole (ED) y fin de sístole (ES).

Etiquetas de la máscara experta:
    0 fondo · 1 cavidad del VI · 2 miocardio del VI · 3 aurícula izquierda
La segmentación del TP es binaria: positivo = cavidad (máscara == 1).
"""

import numpy as np
import pandas as pd
from PIL import Image

from . import rutas

VISTAS = ("2CH", "4CH")
FASES = ("ED", "ES")
ETIQUETAS = {0: "fondo", 1: "cavidad VI", 2: "miocardio VI", 3: "auricula izquierda"}
CAVIDAD, MIOCARDIO, AURICULA = 1, 2, 3


def nombre_archivo(paciente, vista, fase):
    return f"{paciente}_{vista}_{fase}.png"


def leer_metadatos(particiones=rutas.PARTICIONES):
    """Une los CSV de metadatos en una tabla con una fila por cuadro."""
    if isinstance(particiones, str):
        particiones = (particiones,)
    tablas = []
    for particion in particiones:
        ruta = rutas.metadatos(particion)
        if not ruta.is_file():
            raise FileNotFoundError(f"Falta {ruta}. Ejecutá primero: pixi run exportar")
        tabla = pd.read_csv(ruta)
        tabla.insert(0, "particion", particion)
        tablas.append(tabla)
    return pd.concat(tablas, ignore_index=True)


def leer_png(ruta):
    """PNG de un canal como uint8 (las ecografías y las máscaras están en escala de grises)."""
    with Image.open(ruta) as imagen:
        if imagen.mode not in ("L", "P", "I;16", "I"):
            imagen = imagen.convert("L")
        return np.asarray(imagen)


def cargar_cuadro(particion, paciente, vista, fase):
    """Devuelve (ecografia uint8, mascara uint8 con etiquetas 0-3)."""
    archivo = nombre_archivo(paciente, vista, fase)
    return (leer_png(rutas.ecografia(particion, archivo)),
            leer_png(rutas.mascara(particion, archivo)))


def cavidad(mascara):
    """Máscara binaria de la cavidad del VI (el positivo de la segmentación)."""
    return mascara == CAVIDAD


def cargar_paciente(particion, paciente, metadatos=None):
    """Los cuatro cuadros de un paciente: {(vista, fase): {'imagen', 'mascara', 'fila'}}."""
    if metadatos is None:
        metadatos = leer_metadatos(particion)
    filas = metadatos[(metadatos["particion"] == particion) & (metadatos["patient_id"] == paciente)]
    if len(filas) != 4:
        raise ValueError(f"{paciente} ({particion}): se esperaban 4 cuadros y hay {len(filas)}")
    cuadros = {}
    for _, fila in filas.iterrows():
        imagen, mascara = cargar_cuadro(particion, paciente, fila["view"], fila["phase"])
        cuadros[(fila["view"], fila["phase"])] = {"imagen": imagen, "mascara": mascara, "fila": fila}
    return cuadros


def pacientes(particion, metadatos=None):
    if metadatos is None:
        metadatos = leer_metadatos(particion)
    return sorted(metadatos.loc[metadatos["particion"] == particion, "patient_id"].unique())
