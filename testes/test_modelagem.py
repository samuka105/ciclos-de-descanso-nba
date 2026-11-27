"""Testes da modelagem: recuperação de parâmetros e invariantes."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src import config, modelagem
from src.simulacao import VERDADE


@pytest.fixture(scope="module")
def ajuste_principal(painel_sintetico):
    painel, _ = painel_sintetico
    painel_pp = modelagem.preparar(painel)
    resultado, caminho = modelagem.selecionar_estrutura(painel_pp, "efg")
    return painel_pp, resultado, caminho


def test_alguma_estrutura_e_aceita(ajuste_principal):
    _, resultado, caminho = ajuste_principal
    assert resultado is not None
    assert caminho[-1]["aceito"]


@pytest.mark.parametrize("termo, chave", [("rest_1", "1"), ("rest_2", "2"), ("rest_3p", "3+")])
def test_recupera_efeito_do_descanso(ajuste_principal, termo, chave):
    """Estimativa a < 3 EP do verdadeiro."""
    _, resultado, _ = ajuste_principal
    verdadeiro = VERDADE["efeito_descanso"][chave] * 100
    estimado = resultado.fe_params[termo]
    assert abs(estimado - verdadeiro) < 3 * resultado.bse_fe[termo]


def test_r2_e_icc_no_intervalo_valido(ajuste_principal):
    painel_pp, resultado, _ = ajuste_principal
    r2 = modelagem.r2_nakagawa(resultado)
    assert 0 <= r2["r2_marginal"] <= r2["r2_condicional"] <= 1
    icc = modelagem.calcular_icc(painel_pp, "efg")
    assert 0 < icc["nulo"]["icc"] < 1


def test_icc_recupera_variancia_entre_jogadores(painel_sintetico):
    painel, _ = painel_sintetico
    icc = modelagem.calcular_icc(modelagem.preparar(painel), "efg")
    var_u = icc["nulo"]["var_entre_jogadores"]
    verdadeira = (VERDADE["dp_intercepto"] * 100) ** 2
    assert 0.4 * verdadeira < var_u < 2.5 * verdadeira


def test_estrutura_diagonal_zera_covariancias(ajuste_principal):
    painel_pp, _, _ = ajuste_principal
    resultado, registro = modelagem.ajustar(painel_pp, "efg", "diagonal")
    assert resultado is not None
    cov = np.asarray(resultado.cov_re)
    assert np.allclose(cov - np.diag(np.diag(cov)), 0)


class _ModeloQueFalha:
    """Registra o otimizador pedido e falha, para ver a ordem das tentativas."""

    def __init__(self):
        self.metodos = []

    def fit(self, method, **_):
        self.metodos.append(method)
        raise ValueError("falha simulada")


def test_mascara_limita_os_otimizadores():
    modelo = _ModeloQueFalha()
    resultado, _, _ = modelagem.ajustar_robusto(modelo, free=object())
    assert resultado is None
    assert modelo.metodos == config.METODOS_COM_MASCARA


def test_cenario_so_intercepto(ajuste_principal):
    painel_pp, _, _ = ajuste_principal
    resultado, caminho = modelagem.selecionar_estrutura(painel_pp, "efg", inicio="intercepto")
    assert resultado is not None
    assert [tentativa["estrutura"] for tentativa in caminho] == ["intercepto"]


def test_diagnostico_singular():
    cov = pd.DataFrame([[4.0, 0.0], [0.0, 1e-9]], index=["a", "b"], columns=["a", "b"])
    assert any("praticamente nula" in p for p in modelagem.diagnostico_singular(cov, 100.0))
    cov = pd.DataFrame([[1.0, 0.9999], [0.9999, 1.0]], index=["a", "b"], columns=["a", "b"])
    assert any("correlação" in p for p in modelagem.diagnostico_singular(cov, 100.0))


def test_ic_dos_efeitos_fixos(ajuste_principal, monkeypatch):
    _, resultado, _ = ajuste_principal
    monkeypatch.setattr(config, "NIVEL_CONFIANCA", 0.90)
    tabela = modelagem.tabela_efeitos_fixos(resultado)
    inf, sup = tabela["ic_inf"], tabela["ic_sup"]
    np.testing.assert_allclose((inf + sup) / 2, tabela["estimativa"])
    np.testing.assert_allclose((sup - inf) / 2, stats.norm.ppf(0.95) * tabela["erro_padrao"])
