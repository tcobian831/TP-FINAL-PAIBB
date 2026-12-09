"""Pruebas de la Parte 1.5 y 2: preprocesamiento, inversa y medidas de calidad."""

import numpy as np
import pytest

from camus import calidad, preproceso


def _abanico(alto=300, ancho=240):
    """Imagen sintética: sector circular con cavidad oscura y pared brillante, fondo 0."""
    yy, xx = np.mgrid[:alto, :ancho]
    r = np.hypot(yy - alto / 2, xx)
    ang = np.abs(np.arctan2(yy - alto / 2, xx))
    sector = (r < 0.95 * ancho) & (ang < np.deg2rad(40))
    rng = np.random.default_rng(0)
    img = np.where(sector, 100 + 10 * rng.standard_normal((alto, ancho)), 0)
    cav = np.hypot(yy - alto / 2, xx - 100) < 30
    mio = (np.hypot(yy - alto / 2, xx - 100) < 45) & ~cav
    img[cav & sector] -= 50
    img[mio & sector] += 40
    img = np.where(sector, np.clip(img, 1, 255), 0).astype(np.uint8)
    mascara = np.zeros((alto, ancho), np.uint8)
    mascara[mio] = 2
    mascara[cav] = 1
    return img, mascara, sector


@pytest.mark.parametrize("forma", [(549, 389), (389, 549), (256, 256), (1181, 973), (300, 301)])
def test_transformacion_llega_a_256_y_conserva_proporcion(forma):
    t = preproceso.calcular_transformacion(*forma)
    assert t["alto_redimensionado"] + t["relleno_arriba"] + t["relleno_abajo"] == 256
    assert t["ancho_redimensionado"] + t["relleno_izquierda"] + t["relleno_derecha"] == 256
    assert max(t["alto_redimensionado"], t["ancho_redimensionado"]) == 256
    assert abs(t["alto_redimensionado"] / t["ancho_redimensionado"] - forma[0] / forma[1]) < 0.02
    assert abs(t["relleno_izquierda"] - t["relleno_derecha"]) <= 1


@pytest.mark.parametrize("config", ["base", "clahe", "nlm_clahe"])
def test_preparar_formas_rango_y_mascara_binaria(config):
    img, mascara, _ = _abanico()
    e = preproceso.preparar(img, mascara, config)
    assert e["x"].shape == (256, 256) and e["x"].dtype == np.float32
    assert 0 <= e["x"].min() and e["x"].max() <= 1
    assert set(np.unique(e["y"])) <= {0, 1}
    t = e["transformacion"]
    assert e["x"][:, : t["relleno_izquierda"]].max() == 0  # relleno negro


@pytest.mark.parametrize("config", ["clahe", "nlm_clahe"])
def test_realce_no_ilumina_el_fondo_fuera_del_sector(config):
    img, mascara, sector = _abanico()
    e = preproceso.preparar(img, mascara, config)
    reducida = preproceso.quitar_relleno(e["x"], e["transformacion"])
    fondo = preproceso.redimensionar(img, e["transformacion"]) == 0
    assert reducida[fondo].max() == 0


def test_nlm_reduce_el_ruido_en_una_region_homogenea():
    img, mascara, sector = _abanico()
    t = preproceso.calcular_transformacion(*img.shape)
    reducida = preproceso.redimensionar(img, t)
    msk = preproceso.redimensionar(mascara, t, preproceso.cv2.INTER_NEAREST)
    filtrada = preproceso.nlm(reducida, sigma=10)
    cav = calidad.rois_expertas(msk, reducida > 0, erosion_px=2)["cavidad"]
    assert filtrada[cav].std() < 0.6 * reducida[cav].std()


def test_preparar_es_determinista():
    img, mascara, _ = _abanico()
    a = preproceso.preparar(img, mascara, "nlm_clahe")["x"]
    b = preproceso.preparar(img, mascara, "nlm_clahe")["x"]
    assert np.array_equal(a, b)


def test_huella_cambia_con_los_parametros(monkeypatch):
    from camus import entradas
    base = entradas.huella("nlm_clahe")
    original = preproceso.parametros

    def modificada(config="base"):
        p = dict(original(config))
        p["nlm_sigma"] = p.get("nlm_sigma", 0) + 1
        return p

    monkeypatch.setattr(preproceso, "parametros", modificada)
    assert entradas.huella("nlm_clahe") != base


@pytest.mark.skipif(not __import__("camus.rutas", fromlist=["x"]).metadatos("validation").is_file(),
                    reason="datos no exportados (pixi run exportar)")
def test_cache_de_entradas_coincide_con_preparar(tmp_path):
    from camus import datos, entradas
    d = entradas.cargar("nlm_clahe", "validation", carpeta=tmp_path)
    assert d["x"].shape == (200, 256, 256) and d["y"].shape == (200, 256, 256)
    assert entradas.esta_al_dia("nlm_clahe", "validation", carpeta=tmp_path)
    i = 7
    imagen, mascara = datos.cargar_cuadro("validation", d["patient_id"][i], d["view"][i], d["phase"][i])
    e = preproceso.preparar(imagen, mascara, "nlm_clahe")
    assert np.array_equal(np.rint(e["x"] * 255).astype(np.uint8), d["x"][i])
    prob = preproceso.restaurar_probabilidad(d["y"][i].astype(np.float32), entradas.transformacion(d, i))
    assert prob.shape == imagen.shape


def test_restaurar_vuelve_a_la_grilla_original_y_dice_alto():
    img, mascara, _ = _abanico()
    e = preproceso.preparar(img, mascara)
    prob = preproceso.restaurar_probabilidad(e["y"].astype(np.float32), e["transformacion"])
    assert prob.shape == img.shape
    assert preproceso.dice_ida_y_vuelta(mascara) > 0.97


def test_sector_y_rois_quedan_dentro_del_sector():
    img, mascara, sector = _abanico()
    estimado = calidad.mascara_sector(img)
    assert preproceso.dice(estimado, sector) > 0.99
    rois = calidad.rois_expertas(mascara, estimado)
    assert rois["cavidad"].any() and rois["miocardio"].any()
    assert not (rois["cavidad"] & ~estimado).any()


def test_cnr_y_auc_detectan_contraste():
    img, mascara, sector = _abanico()
    rois = calidad.rois_expertas(mascara, sector)
    assert calidad.cnr(img, rois["cavidad"], rois["miocardio"]) > 3
    assert calidad.auc_separacion(img, rois["cavidad"], rois["miocardio"]) > 0.99


def test_ruido_blanco_sin_correlacion_y_sigma_bien_estimado():
    rng = np.random.default_rng(1)
    img = np.clip(120 + 10 * rng.standard_normal((200, 200)), 0, 255).astype(np.uint8)
    sector = np.ones_like(img, bool)
    assert calidad.sigma_wavelet(img, sector) == pytest.approx(10, rel=0.1)
    assert calidad.sigma_diferencias(img, sector) == pytest.approx(10, rel=0.1)
    lx, ly = calidad.longitud_correlacion(img, sector)
    assert lx < 1 and ly < 1


def test_ruido_correlacionado_tiene_grano_mayor():
    from scipy import ndimage as ndi
    rng = np.random.default_rng(2)
    ruido = ndi.gaussian_filter(rng.standard_normal((200, 200)), 2)
    img = np.clip(120 + 40 * ruido / ruido.std(), 0, 255).astype(np.uint8)
    lx, ly = calidad.longitud_correlacion(img, np.ones_like(img, bool))
    assert lx > 1.5 and ly > 1.5
