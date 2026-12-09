"""Rutas del proyecto.

Los datos viven por defecto en `data/` dentro del repositorio. Para usar otra carpeta
(por ejemplo Google Drive en Colab) se define la variable de entorno CAMUS_DATOS:

    PowerShell:  $env:CAMUS_DATOS = "D:\\datos\\camus"
    Colab:       os.environ["CAMUS_DATOS"] = "/content/drive/MyDrive/camus"

Dentro de esa carpeta se espera:

    parquet/{train,validation,test}-00000-of-00001.parquet   (descargados)
    CAMUS_PNG/Ecografias/{particion}/{paciente}_{vista}_{fase}.png   (generados)
    CAMUS_PNG/Mascaras/{particion}/{paciente}_{vista}_{fase}.png
    CAMUS_PNG/metadatos_{particion}.csv
"""

import os
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
DATOS = Path(os.environ.get("CAMUS_DATOS", RAIZ / "data"))
PARQUET = DATOS / "parquet"
PNG = DATOS / "CAMUS_PNG"
ECOGRAFIAS = PNG / "Ecografias"
MASCARAS = PNG / "Mascaras"

CONFIG = RAIZ / "config"
RESULTADOS = RAIZ / "resultados"
MODELOS = RAIZ / "modelos"

PARTICIONES = ("train", "validation", "test")


def parquet(particion):
    return PARQUET / f"{particion}-00000-of-00001.parquet"


def metadatos(particion):
    return PNG / f"metadatos_{particion}.csv"


def ecografia(particion, archivo):
    return ECOGRAFIAS / particion / archivo


def mascara(particion, archivo):
    return MASCARAS / particion / archivo


def resultados(*partes):
    """Carpeta (o archivo) dentro de resultados/, creando la carpeta si hace falta."""
    ruta = RESULTADOS.joinpath(*partes)
    (ruta if not ruta.suffix else ruta.parent).mkdir(parents=True, exist_ok=True)
    return ruta
