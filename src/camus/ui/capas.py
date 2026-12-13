"""Disposición de los 4 cuadros en el visor y manejo de capas de Napari.

Los cuadros van en una grilla 2 x 2 (filas = 2CH, 4CH; columnas = ED, ES) mediante `translate`
en mm, con `scale` = espaciado. Todas las capas de un cuadro comparten escala y desplazamiento,
así quedan superpuestas en su celda y la regla de Napari marca mm reales. Las capas de
geometría y de texto se dibujan directamente en coordenadas del mundo (mm).
"""

import numpy as np

from .sesion import CUADROS, FASES, VISTAS

MARGEN_MM = 12.0
COLORES_EXPERTO = {0: "transparent", 1: "#257de0", 2: "#f47230", 3: "#00b894", None: "transparent"}
COLOR_UNET = {0: "transparent", 1: "#ffd400", None: "transparent"}
COLORES_ERRORES = {0: "transparent", 1: "#2ca02c", 2: "#e5322d", 3: "#1f77ff", None: "transparent"}
COLORES_ROIS = {0: "transparent", 1: "#257de0", 2: "#f47230", None: "transparent"}


def disposicion(sesion):
    """{(vista, fase): {'escala': (sy, sx), 'translate': (ty, tx), 'tamano_mm': (alto, ancho)}}"""
    tamanos = {}
    for clave in CUADROS:
        sy, sx = sesion.espaciado(*clave)
        alto, ancho = sesion.cuadros[clave]["imagen"].shape
        tamanos[clave] = (sy, sx, alto * sy, ancho * sx)
    celda_alto = max(t[2] for t in tamanos.values()) + MARGEN_MM
    celda_ancho = max(t[3] for t in tamanos.values()) + MARGEN_MM
    return {
        (v, f): {"escala": (tamanos[(v, f)][0], tamanos[(v, f)][1]),
                 "translate": (VISTAS.index(v) * celda_alto, FASES.index(f) * celda_ancho),
                 "tamano_mm": (tamanos[(v, f)][2], tamanos[(v, f)][3])}
        for v, f in CUADROS
    }


def a_mundo(puntos_px, celda):
    """(fila, columna) en píxeles del cuadro -> coordenadas del mundo en mm."""
    return np.asarray(puntos_px, float) * np.array(celda["escala"]) + np.array(celda["translate"])


def mapa_colores(colores):
    from napari.utils.colormaps import DirectLabelColormap
    return DirectLabelColormap(color_dict=colores)


def quitar(viewer, nombre):
    if nombre in viewer.layers:
        viewer.layers.remove(nombre)


def quitar_que_contengan(viewer, texto):
    for capa in [c for c in viewer.layers if texto in c.name]:
        viewer.layers.remove(capa)


def imagen(viewer, nombre, datos, celda, **kw):
    if nombre in viewer.layers:
        capa = viewer.layers[nombre]
        capa.data = datos
        for k, v in kw.items():
            setattr(capa, k, v)
        return capa
    return viewer.add_image(datos, name=nombre, scale=celda["escala"], translate=celda["translate"], **kw)


def etiquetas(viewer, nombre, datos, celda, colores, contorno=0, **kw):
    if nombre in viewer.layers:
        capa = viewer.layers[nombre]
        capa.data = datos
    else:
        capa = viewer.add_labels(datos, name=nombre, scale=celda["escala"], translate=celda["translate"], **kw)
    capa.colormap = mapa_colores(colores)
    capa.contour = contorno
    return capa


def lineas(viewer, nombre, segmentos, color, ancho_mm):
    """Segmentos [(2, 2), ...] en coordenadas del mundo como una capa Shapes de líneas."""
    quitar(viewer, nombre)
    if not segmentos:
        return None
    return viewer.add_shapes([np.asarray(s) for s in segmentos], shape_type="line", name=nombre,
                             edge_color=color, edge_width=ancho_mm, face_color="transparent")


def textos(viewer, nombre, posiciones, rotulos, color="white", tamano=10):
    """Rótulos de texto en coordenadas del mundo (capa Points con marcadores invisibles)."""
    quitar(viewer, nombre)
    if not rotulos:
        return None
    kw = dict(name=nombre, features={"texto": list(rotulos)}, size=0.01, face_color="transparent",
              text={"string": "{texto}", "color": color, "size": tamano, "anchor": "upper_left"})
    try:
        capa = viewer.add_points(np.asarray(posiciones, float), border_color="transparent", **kw)
    except TypeError:  # versiones de napari con edge_* en lugar de border_*
        capa = viewer.add_points(np.asarray(posiciones, float), edge_color="transparent", **kw)
    capa.editable = False
    return capa
