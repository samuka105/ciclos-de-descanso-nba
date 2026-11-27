import numpy as np
import pytest
from scipy import stats

from src import relatorios


def test_qq_reduzido_mantem_as_pontas():
    n = 71_517
    teorico, amostra = relatorios._pontos_qq(np.random.default_rng(1).normal(size=n))
    assert len(teorico) == len(amostra) == 5000
    assert teorico[0] == pytest.approx(stats.norm.ppf(0.5 / n))
    assert teorico[-1] == pytest.approx(stats.norm.ppf(1 - 0.5 / n))
    teorico, _ = relatorios._pontos_qq(np.arange(4.0))
    assert teorico == pytest.approx(stats.norm.ppf([0.125, 0.375, 0.625, 0.875]))
