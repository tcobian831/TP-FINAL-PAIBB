"""Pruebas del widget (Parte 6): la lógica reproduce los CSV de las partes 4 y 5 y la ventana
se arma sin pantalla."""

import os

import numpy as np
import pytest

from camus import rutas

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

hay_datos = pytest.mark.skipif(
    not rutas.metadatos("validation").is_file() or not (rutas.MODELOS / "base.pt").is_file(),
    reason="faltan datos exportados o pesos del modelo")

COMBINACIONES = [("exp", "exp"), ("auto", "exp"), ("exp", "auto"), ("auto", "auto")]


@pytest.fixture(scope="module")
def sesion():
    from camus.ui.sesion import Sesion
    return Sesion()


@hay_datos
@pytest.mark.parametrize("paciente", ["patient0200", "patient0206"])
def test_reproduce_csv_de_validacion(sesion, paciente):
    sesion.cargar_paciente("validation", paciente)
    sesion.segmentar("base")
    comparacion = sesion.comparar_csv()
    assert comparacion["ok"], comparacion
    assert comparacion["maximo"] < 1e-6


@hay_datos
def test_cambiar_seleccion_no_vuelve_a_inferir(sesion, monkeypatch):
    from camus import estudio
    sesion.cargar_paciente("validation", "patient0200")
    sesion.segmentar("base")
    llamadas = []
    monkeypatch.setattr(estudio, "paciente", lambda *a, **k: llamadas.append(1))
    fe = {c: sesion.seleccion(*c)["FE"] for c in COMBINACIONES}
    fe_comun = {c: sesion.seleccion(*c, comun=True)["FE"] for c in COMBINACIONES}
    assert not llamadas
    assert len(set(np.round(list(fe.values()), 6))) == 4
    assert fe[("exp", "exp")] == pytest.approx(sesion.f["FE_ref"])
    assert fe[("exp", "auto")] == pytest.approx(sesion.f["FE_ES"])
    assert fe_comun[("auto", "auto")] == pytest.approx(sesion.f["comun_FE_ambas"])


@hay_datos
def test_seleccion_sustituye_una_sola_fase(sesion):
    sesion.cargar_paciente("validation", "patient0200")
    sesion.segmentar("base")
    sólo_es = sesion.seleccion("exp", "auto")
    assert sólo_es["VFD"] == pytest.approx(sólo_es["VFD_ref"])      # ED sigue siendo experta
    assert sólo_es["VFS"] == pytest.approx(sesion.f["VFS_auto"])


@hay_datos
def test_falla_geometrica_muestra_motivo_y_valor_vacio(sesion):
    sesion.cargar_paciente("validation", "patient0294")
    sesion.segmentar("base")
    r = sesion.seleccion("auto", "auto")
    assert np.isnan(r["FE"]) and "eje fuera" in r["estado"]
    assert np.isfinite(r["FE_ref"])


@hay_datos
def test_usar_unet_sin_segmentar_avisa(sesion):
    sesion.cargar_paciente("validation", "patient0200")
    with pytest.raises(RuntimeError):
        sesion.seleccion("auto", "exp")
    assert np.isfinite(sesion.seleccion()["FE"])


@hay_datos
def test_geometria_en_pixeles_dentro_de_la_imagen(sesion):
    sesion.cargar_paciente("validation", "patient0200")
    g, estado = sesion.geometria("2CH", "ED", "exp")
    alto, ancho = sesion.cuadros[("2CH", "ED")]["imagen"].shape
    assert estado == "ok" and g["cortes"].shape == (20, 2, 2)
    puntos = np.concatenate([g["eje"], g["cortes"].reshape(-1, 2)])
    assert (puntos[:, 0] >= -1).all() and (puntos[:, 0] <= alto).all()
    assert (puntos[:, 1] >= -1).all() and (puntos[:, 1] <= ancho).all()
    # el ápex queda a la izquierda de la base (columna menor)
    assert g["eje"][1, 1] < g["eje"][0, 1]


@hay_datos
def test_modelo_nlm_clahe_reproduce_dice_de_validacion(sesion):
    sesion.cargar_paciente("validation", "patient0200")
    sesion.segmentar("nlm_clahe")
    comparacion = sesion.comparar_csv()
    assert comparacion["ok"], comparacion


@hay_datos
def test_ventana_sin_pantalla(sesion):
    from camus.ui.ventana import crear_ventana
    viewer, panel = crear_ventana(show=False)
    try:
        panel.cargar("validation", "patient0200")
        nombres = [c.name for c in viewer.layers]
        assert sum("ecografía" in n for n in nombres) == 4
        panel.segmentar()
        panel.combo_ed.setCurrentIndex(0)   # experto
        panel.combo_es.setCurrentIndex(1)   # U-Net
        fe = panel.resultado_actual["FE"]
        assert fe == pytest.approx(panel.sesion.f["FE_ES"])
        assert any("cortes" in c.name for c in viewer.layers)
        assert "FE" in panel.informe.toPlainText()
        panel.ver_entrada("nlm_clahe")
        panel.diagnosticar("2CH ED")
        assert any("ROIs" in c.name for c in viewer.layers)
    finally:
        viewer.close()
