"""Pruebas del cruce calidad vs segmentación: el bootstrap por paciente."""

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
cruce = importlib.import_module("08_cruce_calidad")


def _tabla(rho_signo=1, pacientes=30, por_paciente=4, ruido=0.0, semilla=0):
    rng = np.random.default_rng(semilla)
    x = rng.normal(size=pacientes * por_paciente)
    y = rho_signo * x + ruido * rng.normal(size=x.size)
    return pd.DataFrame({"patient_id": np.repeat(np.arange(pacientes), por_paciente), "x": x, "y": y})


def test_relacion_perfecta_da_rho_1_e_ic_angosto():
    rho, lo, hi, n, npac = cruce.spearman_bootstrap(_tabla(), "x", "y", n=200)
    assert rho == pytest.approx(1.0) and lo == pytest.approx(1.0) and npac == 30 and n == 120


def test_sin_relacion_el_ic_incluye_cero():
    rng = np.random.default_rng(1)
    t = _tabla()
    t["y"] = rng.normal(size=len(t))
    rho, lo, hi, *_ = cruce.spearman_bootstrap(t, "x", "y", n=300)
    assert lo < 0 < hi


def test_relacion_negativa():
    rho, lo, hi, *_ = cruce.spearman_bootstrap(_tabla(-1, ruido=0.5), "x", "y", n=300)
    assert rho < -0.5 and hi < 0
