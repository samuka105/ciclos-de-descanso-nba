"""Fixtures com dados sintéticos em escala reduzida."""

import pandas as pd
import pytest

from src.painel import construir_painel
from src.simulacao import simular


@pytest.fixture(scope="session")
def brutos_sinteticos():
    """Logs sintéticos (jogadores, equipes)."""
    jogadores, equipes = simular(n_equipes=10, n_jogadores=10, semente=123)
    j = pd.concat([log.assign(season=t) for t, log in jogadores.items()], ignore_index=True)
    e = pd.concat([log.assign(season=t) for t, log in equipes.items()], ignore_index=True)
    return j, e


@pytest.fixture(scope="session")
def construcao_sintetica(brutos_sinteticos):
    """(painel, relatório, suspeitos) construídos a partir dos logs sintéticos."""
    return construir_painel(*brutos_sinteticos)


@pytest.fixture(scope="session")
def painel_sintetico(construcao_sintetica):
    """(painel, relatório) construídos a partir dos logs sintéticos."""
    painel, relatorio, _ = construcao_sintetica
    return painel, relatorio
