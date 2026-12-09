"""CSV acumulativo de experimentos: resultados/registro_experimentos.csv.

Una fila por experimento x conjunto x métrica (formato largo), así todas las partes del TP
(diagnóstico, preprocesamiento, segmentación, volúmenes) escriben en el mismo archivo sin
cambiar la cabecera. Nunca se borran filas: cada corrida agrega las suyas con su fecha.

`experimento_id` es un hash de (parte, analisis, metodo, parametros): repetir el mismo
experimento da el mismo id, con otra fecha.

Uso:
    from camus import registro
    registro.registrar(parte="1.5", analisis="comparacion de filtros", metodo="NLM",
                       parametros={"h": 0.8}, conjunto="train (muestra 200 cuadros)",
                       metricas={"cnr_cav_mio": (1.42, 0.31)}, n=200)
"""

import csv
import hashlib
import json
import platform
import subprocess
from datetime import datetime

from . import rutas

COLUMNAS = [
    "experimento_id", "fecha", "parte", "analisis", "metodo", "parametros", "conjunto",
    "n", "metrica", "valor", "desvio", "estadistico", "version_codigo", "plataforma", "observaciones",
]


def ruta_registro():
    return rutas.resultados("registro_experimentos.csv")


def version_codigo():
    """Commit actual del repositorio (con '+cambios' si hay modificaciones sin commitear)."""
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=rutas.RAIZ,
                                capture_output=True, text=True, check=True).stdout.strip()
        sucio = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=rutas.RAIZ,
                               capture_output=True, text=True).stdout.strip()
        return commit + ("+cambios" if sucio else "")
    except Exception:
        return ""


def experimento_id(parte, analisis, metodo, parametros):
    clave = json.dumps([parte, analisis, metodo, parametros], sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(clave.encode("utf-8")).hexdigest()[:10]


def registrar(parte, analisis, metodo, parametros, conjunto, metricas, n=None,
              estadistico="media", observaciones="", ruta=None):
    """Agrega una fila por métrica. `metricas`: {nombre: valor} o {nombre: (valor, desvio)}."""
    ruta = ruta or ruta_registro()
    ident = experimento_id(parte, analisis, metodo, parametros)
    fecha = datetime.now().isoformat(timespec="seconds")
    version = version_codigo()
    filas = []
    for nombre, valor in metricas.items():
        valor, desvio = valor if isinstance(valor, (tuple, list)) else (valor, "")
        filas.append({
            "experimento_id": ident, "fecha": fecha, "parte": parte, "analisis": analisis,
            "metodo": metodo, "parametros": json.dumps(parametros, sort_keys=True, ensure_ascii=False),
            "conjunto": conjunto, "n": n, "metrica": nombre, "valor": valor, "desvio": desvio,
            "estadistico": estadistico, "version_codigo": version,
            "plataforma": platform.platform(), "observaciones": observaciones,
        })
    nuevo = not ruta.is_file()
    with ruta.open("a", encoding="utf-8", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=COLUMNAS)
        if nuevo:
            escritor.writeheader()
        escritor.writerows(filas)
    return ident
