"""Descarga los tres Parquet de CAMUS ed_es desde Hugging Face y verifica su SHA-256.

Fuente: https://huggingface.co/datasets/MedOtter/CAMUS (carpeta ed_es), licencia CC BY-NC-SA 4.0.
Los archivos quedan en data/parquet/ (o en CAMUS_DATOS/parquet). Lo que ya está y coincide con
config/parquet_sha256.json se saltea; un archivo incompleto o distinto se vuelve a bajar.

Uso:  pixi run descargar      (≈186 MB)
"""

import hashlib
import json
import shutil
import sys
import urllib.request

import _path  # noqa: F401

from camus import rutas

URL = "https://huggingface.co/datasets/MedOtter/CAMUS/resolve/main/ed_es/{particion}-00000-of-00001.parquet"


def sha256(ruta, bloque=1 << 20):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        while datos := f.read(bloque):
            h.update(datos)
    return h.hexdigest()


def descargar(url, destino):
    temporal = destino.with_suffix(".parquet.parcial")
    peticion = urllib.request.Request(url, headers={"User-Agent": "paibb-tp-final"})
    with urllib.request.urlopen(peticion, timeout=60) as respuesta, open(temporal, "wb") as f:
        total = int(respuesta.headers.get("Content-Length") or 0)
        bajado = 0
        while bloque := respuesta.read(1 << 20):
            f.write(bloque)
            bajado += len(bloque)
            if total:
                print(f"\r  {destino.name}: {bajado / 1e6:6.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()
    shutil.move(temporal, destino)


def main():
    esperados = json.loads((rutas.CONFIG / "parquet_sha256.json").read_text(encoding="utf-8"))
    rutas.PARQUET.mkdir(parents=True, exist_ok=True)
    errores = []
    for particion in rutas.PARTICIONES:
        destino = rutas.parquet(particion)
        if destino.is_file() and sha256(destino) == esperados[particion]:
            print(f"{destino.name}: ya está y coincide")
            continue
        print(f"Descargando {destino.name} …")
        descargar(URL.format(particion=particion), destino)
        if sha256(destino) == esperados[particion]:
            print(f"{destino.name}: SHA-256 OK")
        else:
            errores.append(destino.name)
    if errores:
        sys.exit(f"El SHA-256 no coincide para {errores}: la descarga está incompleta o el archivo cambió.")
    print(f"Listo: Parquet en {rutas.PARQUET}. Siguiente paso: pixi run exportar")


if __name__ == "__main__":
    main()
