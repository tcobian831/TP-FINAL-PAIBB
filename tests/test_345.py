import numpy as np
import pytest
import torch
from camus import simpson, red, estudio


def test_cilindro():
    g = lambda d: dict(L=40, d=np.full(20, d))
    assert simpson.volumen(g(20), g(30)) == pytest.approx(18.84955592)


def test_escala():
    y, x = np.indices((140, 220))
    mask = ((x - 125) ** 2 / 100**2 + (y - 70) ** 2 / 45**2 < 1) & (x < 170)
    a, b = [simpson.geometria(mask, s, s) for s in (0.25, 0.5)]
    assert b["cortes"].shape == (20, 2, 2)
    assert simpson.volumen(b, b) == pytest.approx(8 * simpson.volumen(a, a))


def test_vacia():
    with pytest.raises(ValueError):
        simpson.geometria(np.zeros((20, 20)), 1, 1)


@pytest.mark.parametrize("d,s", [(0, 2), (100, 101), (3, 3), (100, np.nan)])
def test_no_valido(d, s):
    with pytest.raises(ValueError):
        simpson.fe(d, s)


def test_compensa():
    f = estudio.efectos(
        dict(
            FE_ref=simpson.fe(120, 50),
            FE_ED=simpson.fe(132, 50),
            FE_ES=simpson.fe(120, 55),
            FE_ambas=simpson.fe(132, 55),
        )
    )
    assert f["compensa"] and f["domina"] == "ES" and abs(f["error_ambas"]) < 1e-9
    assert not estudio.efectos(dict(FE_ref=40, FE_ED=41, FE_ES=39, FE_ambas=41))[
        "compensa"
    ]


def test_islas():
    p = np.zeros((10, 10))
    p[:3, :3] = 0.5
    p[-1, -1] = 1
    assert red.binaria(p, 0.5, False).sum() == 10
    assert red.binaria(p, 0.5, True).sum() == 9


def test_red():
    net = red.UNet()
    x = torch.randn(2, 1, 32, 32)
    y = net(x)
    assert x.shape == y.shape
    loss = red.perdida(y, torch.zeros_like(y))
    loss.backward()
    assert torch.isfinite(loss)
