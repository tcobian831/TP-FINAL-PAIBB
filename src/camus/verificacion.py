"""Parte 1 · Controles de integridad de los datos exportados.

`medir_cuadros` recorre las 2000 parejas imagen-máscara y mide lo que hace falta para
los controles (tamaño, etiquetas, áreas por etiqueta, componentes de la cavidad).
`controles` devuelve una fila por control con ok / detalle, para guardar en CSV.

Controles bloqueantes (el pipeline no debería seguir si fallan): cantidad de cuadros,
4 cuadros por paciente, partición única, archivos presentes, mismas dimensiones,
etiquetas válidas, cavidad no vacía, espaciado positivo, metadatos de paciente coherentes.
Controles informativos: cavidad en más de un componente, área ED <= ES, fases marcadas
como poco confiables o invertidas en el dataset.
"""

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from . import datos, rutas

FILAS_ESPERADAS = {"train": 1600, "validation": 200, "test": 200}
COMBINACIONES = {(v, f) for v in datos.VISTAS for f in datos.FASES}


def medir_cuadro(imagen, mascara, espaciado_mm2=1.0):
    """Medidas de un par imagen-máscara usadas por los controles."""
    etiquetas, cuentas = np.unique(mascara, return_counts=True)
    areas = dict(zip(etiquetas.tolist(), cuentas.tolist()))
    _, n_componentes = ndi.label(mascara == datos.CAVIDAD)
    return {
        "alto_img": imagen.shape[0], "ancho_img": imagen.shape[1], "ndim_img": imagen.ndim,
        "alto_mask": mascara.shape[0], "ancho_mask": mascara.shape[1],
        "etiquetas": " ".join(str(e) for e in etiquetas.tolist()),
        "etiquetas_validas": set(areas) <= set(datos.ETIQUETAS),
        **{f"area_px_{e}": areas.get(e, 0) for e in (1, 2, 3)},
        "area_cavidad_mm2": areas.get(datos.CAVIDAD, 0) * espaciado_mm2,
        "componentes_cavidad": n_componentes,
        "intensidad_media": float(imagen.mean()),
        "fraccion_ceros": float((imagen == 0).mean()),
    }


def medir_cuadros(metadatos, progreso=None):
    """Una fila por cuadro: metadatos + medidas del PNG y de la máscara."""
    filas = []
    iterador = metadatos.itertuples(index=False)
    if progreso is not None:
        iterador = progreso(iterador, total=len(metadatos))
    for fila in iterador:
        ruta_img = rutas.ecografia(fila.particion, fila.archivo)
        ruta_msk = rutas.mascara(fila.particion, fila.archivo)
        registro = {"particion": fila.particion, "archivo": fila.archivo,
                    "existe_img": ruta_img.is_file(), "existe_mask": ruta_msk.is_file()}
        if registro["existe_img"] and registro["existe_mask"]:
            imagen, mascara = datos.leer_png(ruta_img), datos.leer_png(ruta_msk)
            registro.update(medir_cuadro(imagen, mascara, fila.spacing_x * fila.spacing_y))
        filas.append(registro)
    return metadatos.merge(pd.DataFrame(filas), on=["particion", "archivo"], how="left")


def _control(nombre, fallas, detalle_ok, bloqueante=True, total=None):
    fallas = list(fallas)
    return {
        "control": nombre,
        "ok": not fallas,
        "bloqueante": bloqueante,
        "n_casos": len(fallas),
        "total": total,
        "detalle": detalle_ok if not fallas else "; ".join(map(str, fallas[:15]))
                   + (" ..." if len(fallas) > 15 else ""),
    }


def controles(cuadros):
    """Lista de controles sobre la tabla de `medir_cuadros`."""
    resultado = []
    n = len(cuadros)

    conteo = cuadros.groupby("particion").size().to_dict()
    resultado.append(_control(
        "cuadros por particion",
        [f"{p}: {conteo.get(p, 0)} (esperados {e})" for p, e in FILAS_ESPERADAS.items()
         if conteo.get(p, 0) != e],
        ", ".join(f"{p} {conteo.get(p, 0)}" for p in FILAS_ESPERADAS), total=n))

    por_paciente = cuadros.groupby(["particion", "patient_id"])
    incompletos = [f"{pac} ({part}): {sorted(set(zip(g['view'], g['phase'])))}"
                   for (part, pac), g in por_paciente
                   if len(g) != 4 or set(zip(g["view"], g["phase"])) != COMBINACIONES]
    n_pacientes = cuadros.groupby("particion")["patient_id"].nunique().to_dict()
    resultado.append(_control(
        "4 cuadros por paciente (2CH/4CH x ED/ES)", incompletos,
        ", ".join(f"{p} {n_pacientes.get(p, 0)} pacientes" for p in FILAS_ESPERADAS),
        total=por_paciente.ngroups))

    particiones_por_paciente = cuadros.groupby("patient_id")["particion"].nunique()
    resultado.append(_control(
        "cada paciente en una sola particion",
        particiones_por_paciente[particiones_por_paciente > 1].index,
        "sin pacientes compartidos entre train, validation y test",
        total=len(particiones_por_paciente)))

    resultado.append(_control(
        "archivos de imagen y mascara presentes",
        cuadros.loc[~(cuadros["existe_img"] & cuadros["existe_mask"]), "archivo"],
        "todos los PNG existen", total=n))

    presentes = cuadros[cuadros["existe_img"] & cuadros["existe_mask"]]
    resultado.append(_control(
        "imagen de un canal",
        presentes.loc[presentes["ndim_img"] != 2, "archivo"],
        "todas las ecografias son 2D en escala de grises", total=len(presentes)))

    distinto = ((presentes["alto_img"] != presentes["alto_mask"])
                | (presentes["ancho_img"] != presentes["ancho_mask"]))
    resultado.append(_control(
        "imagen y mascara con las mismas dimensiones",
        presentes.loc[distinto, "archivo"], "coinciden en los 2000 cuadros", total=len(presentes)))

    distinto_meta = ((presentes["alto_img"] != presentes["height"])
                     | (presentes["ancho_img"] != presentes["width"]))
    resultado.append(_control(
        "dimensiones del PNG iguales a height/width del Parquet",
        presentes.loc[distinto_meta, "archivo"], "coinciden", total=len(presentes)))

    resultado.append(_control(
        "etiquetas de la mascara en {0,1,2,3}",
        presentes.loc[~presentes["etiquetas_validas"].astype(bool), "archivo"],
        "solo aparecen 0, 1, 2 y 3", total=len(presentes)))

    resultado.append(_control(
        "cavidad (etiqueta 1) no vacia",
        presentes.loc[presentes["area_px_1"] == 0, "archivo"],
        "todas las mascaras tienen cavidad", total=len(presentes)))

    espaciado = cuadros[(cuadros["spacing_x"] <= 0) | (cuadros["spacing_y"] <= 0)
                        | cuadros["spacing_x"].isna() | cuadros["spacing_y"].isna()]
    valores = sorted(set(cuadros["spacing_x"]) | set(cuadros["spacing_y"]))
    resultado.append(_control(
        "espaciado positivo", espaciado["archivo"],
        f"valores distintos: {[round(v, 4) for v in valores]} mm", total=n))

    for campo in ("ef", "sex", "age"):
        inconsistente = [f"{pac} ({part})" for (part, pac), g in por_paciente
                         if g[campo].nunique(dropna=False) > 1]
        resultado.append(_control(
            f"{campo} igual en los 4 cuadros del paciente", inconsistente, "coherente",
            total=por_paciente.ngroups))

    ef = cuadros.drop_duplicates(["particion", "patient_id"])["ef"]
    fuera = cuadros.drop_duplicates(["particion", "patient_id"]).loc[
        ef.isna() | (ef <= 0) | (ef >= 100), "patient_id"]
    resultado.append(_control("FE publicada en (0, 100) %", fuera,
                              f"rango {ef.min():.0f}-{ef.max():.0f} %", total=len(ef)))

    # ---- informativos ----
    varios = presentes[presentes["componentes_cavidad"] > 1]
    resultado.append(_control(
        "cavidad en un solo componente conexo", varios["archivo"],
        "todas las cavidades son un unico componente", bloqueante=False, total=len(presentes)))

    areas = presentes.pivot_table(index=["particion", "patient_id", "view"], columns="phase",
                                  values="area_cavidad_mm2")
    invertidos = areas[areas["ED"] <= areas["ES"]]
    resultado.append(_control(
        "area de cavidad ED > ES en cada vista",
        [f"{pac} {vista} ({part})" for part, pac, vista in invertidos.index],
        "la cavidad es mayor en diastole en todas las vistas", bloqueante=False,
        total=len(areas)))

    poco_confiable = cuadros[~cuadros["cfg_phase_reliable"].astype(bool)]
    resultado.append(_control(
        "fase marcada como confiable en el dataset (cfg_phase_reliable)",
        sorted(set(f"{r.patient_id} {r.view} ({r.particion})" for r in poco_confiable.itertuples())),
        "todas confiables", bloqueante=False, total=n))

    invertida = cuadros[cuadros["phase_direction"] != "forward"]
    resultado.append(_control(
        "secuencia en sentido directo (phase_direction = forward)",
        sorted(set(f"{r.patient_id} {r.view} ({r.particion})" for r in invertida.itertuples())),
        "todas en sentido directo", bloqueante=False, total=n))

    return pd.DataFrame(resultado)
