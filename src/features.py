"""Funções puras que constroem as variáveis do painel."""

import numpy as np
import pandas as pd

from src import config


def converter_minutos(minutos):
    """Minutos em decimal; aceita número ou 'MM:SS', formato de alguns endpoints da NBA."""

    def _em_decimal(valor):
        if isinstance(valor, str) and ":" in valor:
            m, s = valor.split(":")
            return int(m) + int(s) / 60
        return float(valor)

    return pd.Series([_em_decimal(v) for v in minutos], index=minutos.index, dtype=float)


def jogo_em_casa(matchup):
    """1 se em casa ('vs.'), 0 se fora ('@')."""
    em_casa = matchup.str.contains(" vs. ", regex=False)
    fora = matchup.str.contains(" @ ", regex=False)
    if not (em_casa ^ fora).all():
        raise ValueError("MATCHUP em formato inesperado (esperado 'vs.' ou '@')")
    return em_casa.astype(int)


def adversario(matchup):
    """Sigla do adversário, último termo do MATCHUP ('LAL @ BOS' -> 'BOS')."""
    return matchup.str.split().str[-1]


def calcular_dias_descanso(partidas, chave):
    """Dias sem jogo desde a partida anterior da mesma chave (B2B = 0; primeira = NaN).

    A chave deve incluir a temporada: a pausa entre temporadas não é um ciclo de descanso.
    """
    ordenado = partidas.sort_values([*chave, "game_data"])
    diferenca = ordenado.groupby(chave, observed=True)["game_data"].diff().dt.days - 1
    if (diferenca.dropna() < 0).any():
        raise ValueError("duas partidas da mesma unidade na mesma data")
    return diferenca.reindex(partidas.index)


def categorizar_descanso(dias):
    """Dias de descanso -> ciclo ordenado B2B, 1, 2, 3+ (NaN continua NaN)."""
    categorias = pd.cut(
        dias,
        bins=[-0.5, 0.5, 1.5, 2.5, np.inf],
        labels=config.CATEGORIAS_DESCANSO,
    )
    return categorias.astype(pd.CategoricalDtype(config.CATEGORIAS_DESCANSO, ordered=True))


def indicadores_descanso(rest_cat):
    """rest_1, rest_2, rest_3p (ref.: B2B), explícitos para receberem inclinações aleatórias."""
    rotulo = rest_cat.astype(str)
    return pd.DataFrame(
        {
            "rest_1": (rotulo == "1").astype(int),
            "rest_2": (rotulo == "2").astype(int),
            "rest_3p": (rotulo == "3+").astype(int),
        },
        index=rest_cat.index,
    )


def calcular_efg(fgm, fg3m, fga):
    """eFG% = (FGM + 0,5 x FG3M) / FGA."""
    fga = fga.astype(float)
    return (fgm + 0.5 * fg3m) / fga.where(fga > 0)


def calcular_ts(pts, fga, fta):
    """TS% = PTS / (2 x (FGA + 0,44 x FTA)); fator 0,44 de Kubatko et al. (2007)."""
    tentativas = (fga + 0.44 * fta).astype(float)
    return pts / (2 * tentativas.where(tentativas > 0))


def aproveitamento(equipes):
    """Fração de vitórias por equipe e temporada (colunas season, team, win_pct)."""
    return (
        equipes.assign(vitoria=(equipes["WL"] == "W").astype(int))
        .groupby(["season", "TEAM_ABBREVIATION"], as_index=False)["vitoria"]
        .mean()
        .rename(columns={"TEAM_ABBREVIATION": "team", "vitoria": "win_pct"})
    )


def periodo_temporada(datas, temporadas, limites):
    """Terço da temporada pelos dias de calendário decorridos (a pausa de 2019-20 conta)."""
    inicio = temporadas.map(limites["inicio"])
    fim = temporadas.map(limites["fim"])
    fracao = (datas - inicio).dt.days / (fim - inicio).dt.days
    rotulos = pd.cut(fracao, bins=[-np.inf, 1 / 3, 2 / 3, np.inf], labels=config.PERIODOS)
    return rotulos.astype(pd.CategoricalDtype(config.PERIODOS, ordered=True))
