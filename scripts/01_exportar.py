"""Parte 1.1 · Exporta imágenes, máscaras y metadatos de los tres Parquet de CAMUS ed_es.

Misma lógica que `ver_camus.py` (mismos nombres de archivo y carpetas), con tres cambios:
  - las rutas salen de `camus.rutas` (configurables con CAMUS_DATOS);
  - el CSV de metadatos conserva también las columnas que ver_camus.py descartaba
    (calidad de imagen, sexo, edad, frecuencia de cuadro, índices ED/ES, etc.);
  - se verifica el SHA-256 de cada Parquet contra config/parquet_sha256.json
    para garantizar que todos trabajamos con los mismos archivos.

Uso:  pixi run exportar
"""

import csv
import hashlib
import json

import _path  # noqa: F401
from pyarrow.parquet import ParquetFile

from camus import rutas

FILAS_ESPERADAS = {"train": 1600, "validation": 200, "test": 200}
# Las seis primeras son las de ver_camus.py, en el mismo orden.
METADATOS = (
    "patient_id", "view", "phase", "spacing_x", "spacing_y", "ef",
    "image_quality", "sex", "age", "height", "width", "frame_rate",
    "frame_index", "n_frames", "ed_index", "es_index", "phase_direction",
    "cfg_phase_reliable", "gt_manual", "source", "split",
)
FIRMA_PNG = b"\x89PNG\r\n\x1a\n"
ARCHIVO_HASHES = rutas.CONFIG / "parquet_sha256.json"


def sha256(ruta, bloque=1 << 20):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        while datos := f.read(bloque):
            h.update(datos)
    return h.hexdigest()


def verificar_hashes():
    actuales = {p: sha256(rutas.parquet(p)) for p in rutas.PARTICIONES}
    if not ARCHIVO_HASHES.is_file():
        ARCHIVO_HASHES.parent.mkdir(parents=True, exist_ok=True)
        ARCHIVO_HASHES.write_text(json.dumps(actuales, indent=2) + "\n", encoding="utf-8")
        print(f"Hashes de referencia guardados en {ARCHIVO_HASHES.relative_to(rutas.RAIZ)}")
        return
    esperados = json.loads(ARCHIVO_HASHES.read_text(encoding="utf-8"))
    distintos = [p for p in rutas.PARTICIONES if esperados.get(p) != actuales[p]]
    if distintos:
        raise SystemExit(f"Los Parquet {distintos} no coinciden con {ARCHIVO_HASHES.name}: "
                         "son otros archivos o la descarga está incompleta.")
    print("SHA-256 de los tres Parquet: OK")


def exportar_particion(particion):
    parquet = ParquetFile(rutas.parquet(particion))
    if parquet.metadata.num_rows != FILAS_ESPERADAS[particion]:
        raise ValueError(f"{particion}: se esperaban {FILAS_ESPERADAS[particion]} filas.")
    faltan = {"image", "mask", *METADATOS} - set(parquet.schema_arrow.names)
    if faltan:
        raise ValueError(f"{particion}: faltan columnas {sorted(faltan)}.")

    ecografias = rutas.ECOGRAFIAS / particion
    mascaras = rutas.MASCARAS / particion
    ecografias.mkdir(parents=True, exist_ok=True)
    mascaras.mkdir(parents=True, exist_ok=True)

    registros, nombres = [], set()
    for lote in parquet.iter_batches(batch_size=64, columns=["image", "mask", *METADATOS]):
        for fila in lote.to_pylist():
            nombre = f"{fila['patient_id']}_{fila['view']}_{fila['phase']}.png"
            if nombre in nombres:
                raise ValueError(f"{particion}: cuadro duplicado {nombre}.")
            nombres.add(nombre)
            imagen, mascara = fila["image"]["bytes"], fila["mask"]["bytes"]
            if not all(dato and dato.startswith(FIRMA_PNG) for dato in (imagen, mascara)):
                raise ValueError(f"{particion}: PNG inválido o ausente para {nombre}.")
            (ecografias / nombre).write_bytes(imagen)
            (mascaras / nombre).write_bytes(mascara)
            registros.append({"archivo": nombre, **{c: fila[c] for c in METADATOS}})

    with rutas.metadatos(particion).open("w", encoding="utf-8", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=("archivo", *METADATOS))
        escritor.writeheader()
        escritor.writerows(registros)
    print(f"{particion}: {len(registros)} ecografías y {len(registros)} máscaras")


def main():
    faltantes = [rutas.parquet(p).name for p in rutas.PARTICIONES if not rutas.parquet(p).is_file()]
    if faltantes:
        raise SystemExit(f"Faltan en {rutas.PARQUET}: {', '.join(faltantes)} (ver README).")
    verificar_hashes()
    for particion in rutas.PARTICIONES:
        exportar_particion(particion)
    print(f"Archivos guardados en: {rutas.PNG}")


if __name__ == "__main__":
    main()
