"""Parte 1.2-1.3 · Verifica la integridad de los datos exportados.

Salidas (resultados/parte1/):
  cuadros.csv       una fila por cuadro: metadatos + tamaño, etiquetas, áreas por etiqueta
                    y componentes de la cavidad
  verificacion.csv  una fila por control: ok, si es bloqueante, casos y detalle

Uso:  pixi run verificar
Termina con código de error si falla algún control bloqueante.
"""

import sys

import _path  # noqa: F401
from tqdm import tqdm

from camus import datos, rutas, verificacion


def main():
    metadatos = datos.leer_metadatos()
    cuadros = verificacion.medir_cuadros(metadatos, progreso=tqdm)
    cuadros.to_csv(rutas.resultados("parte1", "cuadros.csv"), index=False)

    tabla = verificacion.controles(cuadros)
    tabla.to_csv(rutas.resultados("parte1", "verificacion.csv"), index=False)

    for fila in tabla.itertuples():
        estado = "OK  " if fila.ok else ("FALLA" if fila.bloqueante else "AVISO")
        print(f"[{estado}] {fila.control}: {fila.detalle}")

    fallas = tabla[~tabla["ok"] & tabla["bloqueante"]]
    print(f"\nTablas en {rutas.resultados('parte1').relative_to(rutas.RAIZ)}")
    if len(fallas):
        print(f"{len(fallas)} controles bloqueantes fallaron.")
        sys.exit(1)
    print("Todos los controles bloqueantes pasaron.")


if __name__ == "__main__":
    main()
