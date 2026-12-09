"""Pruebas de la Parte 1: medidas por cuadro, controles y lectura de los datos exportados."""

import numpy as np
import pandas as pd
import pytest

from camus import datos, rutas, verificacion


def _mascara_sintetica():
    m = np.zeros((40, 30), np.uint8)
    m[5:25, 8:20] = 2
    m[8:22, 10:18] = 1
    m[25:35, 8:20] = 3
    return m


def test_medir_cuadro_areas_y_componentes():
    m = _mascara_sintetica()
    medidas = verificacion.medir_cuadro(np.zeros_like(m), m, espaciado_mm2=0.5)
    assert medidas["area_px_1"] == 14 * 8
    assert medidas["area_cavidad_mm2"] == pytest.approx(14 * 8 * 0.5)
    assert medidas["componentes_cavidad"] == 1
    assert medidas["etiquetas_validas"]


def test_medir_cuadro_detecta_etiqueta_invalida_y_dos_componentes():
    m = _mascara_sintetica()
    m[0, 0] = 7
    m[36:38, 0:2] = 1
    medidas = verificacion.medir_cuadro(np.zeros_like(m), m)
    assert not medidas["etiquetas_validas"]
    assert medidas["componentes_cavidad"] == 2


def _tabla_minima(paciente_repetido=False, falta_cuadro=False):
    filas = []
    for particion, n in (("train", 2), ("validation", 1), ("test", 1)):
        for i in range(n):
            paciente = f"p{particion}{i}"
            if paciente_repetido and particion == "test":
                paciente = "ptrain0"
            for vista in datos.VISTAS:
                for fase in datos.FASES:
                    if falta_cuadro and paciente == "ptrain0" and (vista, fase) == ("4CH", "ES"):
                        continue
                    filas.append(dict(
                        particion=particion, patient_id=paciente, view=vista, phase=fase,
                        archivo=datos.nombre_archivo(paciente, vista, fase),
                        spacing_x=0.308, spacing_y=0.308, ef=55.0, sex="F", age=60,
                        height=40, width=30, cfg_phase_reliable=True, phase_direction="forward",
                        existe_img=True, existe_mask=True, ndim_img=2,
                        alto_img=40, ancho_img=30, alto_mask=40, ancho_mask=30,
                        etiquetas_validas=True, area_px_1=100,
                        area_cavidad_mm2=100.0 if fase == "ED" else 60.0,
                        componentes_cavidad=1))
    return pd.DataFrame(filas)


def _estado(tabla, nombre):
    return bool(tabla.loc[tabla["control"] == nombre, "ok"].iloc[0])


def test_controles_detectan_paciente_en_dos_particiones():
    tabla = verificacion.controles(_tabla_minima(paciente_repetido=True))
    assert not _estado(tabla, "cada paciente en una sola particion")


def test_controles_detectan_paciente_incompleto():
    tabla = verificacion.controles(_tabla_minima(falta_cuadro=True))
    assert not _estado(tabla, "4 cuadros por paciente (2CH/4CH x ED/ES)")


def test_controles_caso_correcto_sin_fallas_de_estructura():
    tabla = verificacion.controles(_tabla_minima())
    for nombre in ("4 cuadros por paciente (2CH/4CH x ED/ES)", "cada paciente en una sola particion",
                   "imagen y mascara con las mismas dimensiones", "espaciado positivo",
                   "area de cavidad ED > ES en cada vista"):
        assert _estado(tabla, nombre), nombre


datos_presentes = pytest.mark.skipif(
    not rutas.metadatos("validation").is_file(), reason="datos no exportados (pixi run exportar)")


@datos_presentes
def test_cargar_paciente_real():
    paciente = datos.pacientes("validation")[0]
    cuadros = datos.cargar_paciente("validation", paciente)
    assert set(cuadros) == verificacion.COMBINACIONES
    for cuadro in cuadros.values():
        assert cuadro["imagen"].dtype == np.uint8 and cuadro["imagen"].ndim == 2
        assert cuadro["imagen"].shape == cuadro["mascara"].shape
        assert datos.cavidad(cuadro["mascara"]).any()
