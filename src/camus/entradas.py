"""Parte 2 · Entradas de la red pre-calculadas (caché), para entrenar sin filtrar en cada época.

`preproceso.preparar()` da exactamente lo mismo cuadro por cuadro; esto sólo evita repetir el
NLM (~0,09 s por imagen) en cada época. Un archivo por configuración y partición:

    data/entradas/{config}/{particion}.npz
        x                 uint8  (N, 256, 256)   entrada de la red × 255 (sin pérdida: x = x_uint8 / 255)
        y                 uint8  (N, 256, 256)   cavidad 0/1
        archivo, patient_id, view, phase          clave de cada cuadro
        transformacion    int    (N, 8)           ver CAMPOS_TRANSFORMACION
        huella            str                     hash de parámetros + versión + datos

La huella combina los parámetros de la configuración, la versión del preprocesamiento
(config/preproceso.json) y el SHA-256 de los Parquet. Si no coincide con la actual, el archivo
está desactualizado y `cargar()` lo regenera solo: nunca se entrena con entradas viejas.

Uso en Colab / PyTorch:

    from camus import entradas
    d = entradas.cargar("nlm_clahe", "train")
    x = torch.from_numpy(d["x"]).float().div_(255).unsqueeze(1)   # (N, 1, 256, 256)
    y = torch.from_numpy(d["y"]).float().unsqueeze(1)
    t = entradas.transformacion(d, i)   # dict para preproceso.restaurar_probabilidad
"""

import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import datos, preproceso, rutas

CAMPOS_TRANSFORMACION = (
    "alto_original", "ancho_original", "alto_redimensionado", "ancho_redimensionado",
    "relleno_arriba", "relleno_abajo", "relleno_izquierda", "relleno_derecha",
)


def carpeta_entradas():
    return rutas.DATOS / "entradas"


def ruta(config, particion, carpeta=None):
    return (carpeta or carpeta_entradas()) / config / f"{particion}.npz"


def huella(config):
    general = preproceso.cargar_config()
    hashes = rutas.CONFIG / "parquet_sha256.json"
    contenido = {
        "parametros": preproceso.parametros(config),
        "version": general.get("version"),
        "datos": json.loads(hashes.read_text(encoding="utf-8")) if hashes.is_file() else None,
    }
    return hashlib.sha256(json.dumps(contenido, sort_keys=True).encode()).hexdigest()[:16]


def _preparar_cuadro(args):
    particion, paciente, vista, fase, config = args
    imagen, mascara = datos.cargar_cuadro(particion, paciente, vista, fase)
    e = preproceso.preparar(imagen, mascara, config)
    x = np.rint(e["x"] * 255).astype(np.uint8)
    return x, e["y"], [e["transformacion"][c] for c in CAMPOS_TRANSFORMACION]


def generar(config, particion, carpeta=None, progreso=None, procesos=None):
    """Prepara todos los cuadros de la partición y guarda el .npz. Devuelve la ruta."""
    metadatos = datos.leer_metadatos(particion).sort_values("archivo").reset_index(drop=True)
    tareas = [(particion, r.patient_id, r.view, r.phase, config) for r in metadatos.itertuples()]
    procesos = procesos or max(1, (os.cpu_count() or 2) - 1)
    with ProcessPoolExecutor(max_workers=procesos) as pool:
        resultados = pool.map(_preparar_cuadro, tareas, chunksize=8)
        if progreso is not None:
            resultados = progreso(resultados, total=len(tareas), desc=f"{config}/{particion}")
        resultados = list(resultados)
    destino = ruta(config, particion, carpeta)
    destino.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destino,
        x=np.stack([r[0] for r in resultados]),
        y=np.stack([r[1] for r in resultados]),
        transformacion=np.array([r[2] for r in resultados], dtype=np.int32),
        archivo=metadatos["archivo"].to_numpy(str),
        patient_id=metadatos["patient_id"].to_numpy(str),
        view=metadatos["view"].to_numpy(str),
        phase=metadatos["phase"].to_numpy(str),
        huella=np.array(huella(config)),
        config=np.array(json.dumps(preproceso.parametros(config), sort_keys=True)),
    )
    return destino


def esta_al_dia(config, particion, carpeta=None):
    destino = ruta(config, particion, carpeta)
    if not destino.is_file():
        return False
    with np.load(destino) as d:
        return str(d["huella"]) == huella(config)


def cargar(config, particion, carpeta=None, progreso=None):
    """Entradas pre-calculadas como dict de arrays; las regenera si faltan o están desactualizadas."""
    if not esta_al_dia(config, particion, carpeta):
        print(f"Entradas {config}/{particion} ausentes o desactualizadas: se regeneran.")
        generar(config, particion, carpeta, progreso)
    with np.load(ruta(config, particion, carpeta)) as d:
        return {k: d[k] for k in d.files}


def transformacion(d, i):
    """Transformación del cuadro i como dict, lista para preproceso.restaurar_probabilidad."""
    return dict(zip(CAMPOS_TRANSFORMACION, (int(v) for v in d["transformacion"][i])))
