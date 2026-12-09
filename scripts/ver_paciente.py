"""Parte 1.3 · Abre en Napari los cuatro cuadros de un paciente con su máscara experta.

Cada cuadro (2CH/4CH x ED/ES) es una capa Image con su máscara como capa Labels encima,
en modo grilla. La escala es el espaciado del dataset (mm), así las reglas y las medidas
de Napari quedan en milímetros.

Uso:
  pixi run ver-paciente                      # los 3 pacientes de desarrollo, uno por vez
  pixi run ver-paciente --paciente patient0039
  pixi run ver-paciente --particion validation --paciente patient0401
  pixi run ver-paciente --solo-cavidad       # máscara binaria (== 1), la que se usa para entrenar
"""

import argparse
import json

import _path  # noqa: F401
import napari
import numpy as np

from camus import datos, rutas

COLORES = {0: "transparent", 1: "#257de0", 2: "#f47230", 3: "#00b894"}


def agregar_paciente(viewer, particion, paciente, solo_cavidad=False):
    cuadros = datos.cargar_paciente(particion, paciente)
    for vista in datos.VISTAS:
        for fase in datos.FASES:
            cuadro = cuadros[(vista, fase)]
            fila = cuadro["fila"]
            escala = (fila["spacing_y"], fila["spacing_x"])
            nombre = f"{paciente} {vista} {fase}"
            viewer.add_image(cuadro["imagen"], name=nombre, scale=escala, contrast_limits=(0, 255),
                             metadata={"calidad": fila["image_quality"], "ef": fila["ef"]})
            mascara = cuadro["mascara"]
            if solo_cavidad:
                mascara = datos.cavidad(mascara).astype(np.uint8)
            capa = viewer.add_labels(mascara, name=f"{nombre} máscara", scale=escala, opacity=0.4)
            try:  # napari 0.5
                from napari.utils.colormaps import DirectLabelColormap
                capa.colormap = DirectLabelColormap(color_dict={**COLORES, None: "transparent"})
            except Exception:
                pass
    viewer.grid.enabled = True
    viewer.grid.stride = 2  # imagen + máscara comparten celda
    viewer.grid.shape = (2, 2)
    fila = cuadros[("2CH", "ED")]["fila"]
    viewer.title = (f"{paciente} ({particion}) · calidad 2CH {cuadros[('2CH', 'ED')]['fila']['image_quality']}"
                    f" / 4CH {cuadros[('4CH', 'ED')]['fila']['image_quality']} · FE publicada {fila['ef']:.0f} %")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--particion", default="train", choices=rutas.PARTICIONES)
    parser.add_argument("--paciente", help="p. ej. patient0039; por defecto, los de config/pacientes_desarrollo.json")
    parser.add_argument("--solo-cavidad", action="store_true", help="mostrar solo la cavidad (máscara == 1)")
    args = parser.parse_args()

    if args.paciente:
        lista = [(args.particion, args.paciente)]
    else:
        config = json.loads((rutas.CONFIG / "pacientes_desarrollo.json").read_text(encoding="utf-8"))
        lista = [(config["particion"], p) for p in config["pacientes"].values()]

    for particion, paciente in lista:
        viewer = napari.Viewer()
        agregar_paciente(viewer, particion, paciente, args.solo_cavidad)
    napari.run()


if __name__ == "__main__":
    main()
