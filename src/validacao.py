"""Limpeza de dados em três fases: triagem, diagnóstico e tratamento (Van den Broeck et al., 2005).

Limites rígidos: valor impossível ou incoerente interrompe o pipeline. Limites suaves: o valor
só é marcado, com diagnóstico e tratamento definidos em TRIAGEM. Os brutos nunca são editados.
"""

import pandas as pd

from src import config

COLUNAS_JOGADORES = [
    "SEASON_ID",
    "PLAYER_ID",
    "PLAYER_NAME",
    "TEAM_ID",
    "TEAM_ABBREVIATION",
    "GAME_ID",
    "GAME_DATE",
    "MATCHUP",
    "WL",
    "MIN",
    "FGM",
    "FGA",
    "FG3M",
    "FG3A",
    "FTM",
    "FTA",
    "PTS",
]
COLUNAS_EQUIPES = [
    "SEASON_ID",
    "TEAM_ID",
    "TEAM_ABBREVIATION",
    "GAME_ID",
    "GAME_DATE",
    "MATCHUP",
    "WL",
]
# Tipos, unidades e domínios de cada coluna: referencias/dicionario-de-dados.csv.
COLUNAS_PAINEL = [
    "player_id",
    "player_nome",
    "season",
    "game_id",
    "game_data",
    "team",
    "opponent",
    "dias_descanso",
    "rest_cat",
    "rest_1",
    "rest_2",
    "rest_3p",
    "afastamento_longo",
    "is_home",
    "opp_quality",
    "season_period",
    "temporada_atipica",
    "min",
    "fgm",
    "fga",
    "fg3m",
    "fta",
    "pts",
    "efg",
    "ts",
]
# Diagnóstico e tratamento de cada tipo de suspeito
_COERENTE = "extremo verdadeiro: coerente com FGM, FG3M, FTM e PTS"
TRIAGEM = {
    "minuto_zero": (
        "extremo verdadeiro: aparição de segundos, arredondada para 0 no log",
        "mantido; a partida conta no cálculo do descanso",
    ),
    "descanso_apos_minuto_zero": (
        "normal verdadeiro: a partida anterior foi disputada, ainda que por segundos",
        "mantido",
    ),
    "efg_acima_do_limite": (_COERENTE, "mantido"),
    "ts_acima_do_limite": (_COERENTE, "mantido"),
    "efg_atipica_do_jogador": (_COERENTE, "mantido"),
    "ts_atipica_do_jogador": (_COERENTE, "mantido"),
    "afastamento_longo": (
        "extremo verdadeiro: pausa do All-Star, lesão ou interrupção de 2020",
        "mantido; a análise de sensibilidade o exclui",
    ),
}


class ErroValidacao(ValueError):
    """Problema nos dados que interrompe o pipeline (código de saída 2)."""


def _exigir_colunas(tabela, colunas, nome):
    faltantes = [c for c in colunas if c not in tabela.columns]
    if faltantes:
        raise ErroValidacao(f"{nome}: colunas ausentes {faltantes}")


def _exigir_sem_ausentes(tabela, colunas, nome):
    nulos = tabela[colunas].isna().sum()
    nulos = nulos[nulos > 0]
    if not nulos.empty:
        raise ErroValidacao(f"{nome}: valores ausentes inesperados {nulos.to_dict()}")


def validar_log_jogadores(log):
    """Confere colunas, ausentes, duplicatas e a coerência das contagens.

    Devolve o próprio log, para ler_brutos encadear o .assign().
    """
    nome = "log de jogadores"
    _exigir_colunas(log, COLUNAS_JOGADORES, nome)
    # WL pode faltar: o aproveitamento vem do log de equipes, e o WL daqui não é usado.
    _exigir_sem_ausentes(log, [c for c in COLUNAS_JOGADORES if c != "WL"], nome)
    if log.duplicated(["PLAYER_ID", "GAME_ID"]).any():
        raise ErroValidacao(f"{nome}: há pares (PLAYER_ID, GAME_ID) duplicados")
    contagens = log[["FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA", "PTS"]].apply(pd.to_numeric)
    for col in contagens:
        if (contagens[col] < 0).any():
            raise ErroValidacao(f"{nome}: valores negativos em {col}")
    for parte, total in [("FGM", "FGA"), ("FG3M", "FGM"), ("FG3M", "FG3A"), ("FTM", "FTA")]:
        if (contagens[parte] > contagens[total]).any():
            raise ErroValidacao(f"{nome}: {parte} maior que {total}")
    if (contagens["PTS"] != 2 * contagens["FGM"] + contagens["FG3M"] + contagens["FTM"]).any():
        raise ErroValidacao(f"{nome}: PTS diferente de 2 x FGM + FG3M + FTM")
    return log


def validar_log_equipes(log):
    """Colunas, ausentes, duplicatas e WL só com W ou L."""
    nome = "log de equipes"
    _exigir_colunas(log, COLUNAS_EQUIPES, nome)
    _exigir_sem_ausentes(log, COLUNAS_EQUIPES, nome)
    if log.duplicated(["TEAM_ID", "GAME_ID"]).any():
        raise ErroValidacao(f"{nome}: há pares (TEAM_ID, GAME_ID) duplicados")
    if not set(log["WL"].unique()) <= {"W", "L"}:
        raise ErroValidacao(f"{nome}: WL fora de {{W, L}}")
    return log


def validar_consistencia_entre_logs(jogadores, equipes):
    """Confere duas equipes e um vencedor por partida e a soma dos jogadores contra a equipe."""
    nome = "logs de jogadores e equipes"
    totais = ["PTS", "FGM", "FGA"]
    _exigir_colunas(equipes, totais, "log de equipes")
    por_partida = equipes.groupby("GAME_ID")["WL"]
    if not (por_partida.size() == 2).all():
        raise ErroValidacao(f"{nome}: partida sem exatamente duas equipes")
    if not (por_partida.nunique() == 2).all():
        raise ErroValidacao(f"{nome}: partida sem exatamente um vencedor")
    chave = ["GAME_ID", "TEAM_ABBREVIATION"]
    soma = jogadores.groupby(chave)[totais].sum().sort_index()
    equipe = equipes.set_index(chave)[totais].sort_index()
    if not soma.index.equals(equipe.index):
        raise ErroValidacao(f"{nome}: jogadores e equipes cobrem partidas diferentes")
    if not soma.eq(equipe).all().all():
        raise ErroValidacao(f"{nome}: soma dos jogadores difere do total da equipe")


def validar_painel(painel):
    """Esquema, chave única, domínios e indicadores coerentes com rest_cat."""
    nome = "painel analítico"
    _exigir_colunas(painel, COLUNAS_PAINEL, nome)
    _exigir_sem_ausentes(painel, COLUNAS_PAINEL, nome)
    if painel.duplicated(["player_id", "game_id"]).any():
        raise ErroValidacao(f"{nome}: chave (player_id, game_id) duplicada")
    if (painel["player_id"] <= 0).any():
        raise ErroValidacao(f"{nome}: player_id fora do domínio")
    if (painel["min"] < 0).any():
        raise ErroValidacao(f"{nome}: min negativo")
    ano_inicial = painel["season"].str[:4].astype(int)
    ano = painel["game_data"].dt.year
    if ((ano < ano_inicial) | (ano > ano_inicial + 1)).any():
        raise ErroValidacao(f"{nome}: game_data fora da temporada")

    categorias = set(painel["rest_cat"].astype(str).unique())
    if not categorias <= set(config.CATEGORIAS_DESCANSO):
        raise ErroValidacao(f"{nome}: rest_cat fora do domínio: {categorias}")
    if not set(painel["season_period"].astype(str).unique()) <= set(config.PERIODOS):
        raise ErroValidacao(f"{nome}: season_period fora do domínio")
    if (painel["dias_descanso"] < 0).any():
        raise ErroValidacao(f"{nome}: dias_descanso negativo")
    # Máximo teórico 1,5: todas as tentativas convertidas, todas de três pontos.
    for col in ["efg", "ts"]:
        if ((painel[col] < 0) | (painel[col] > 1.5)).any():
            raise ErroValidacao(f"{nome}: {col} fora do intervalo [0, 1,5]")
    if ((painel["opp_quality"] < -0.5) | (painel["opp_quality"] > 0.5)).any():
        raise ErroValidacao(f"{nome}: opp_quality fora de [-0,5; 0,5]")
    if (painel["fga"] < config.MIN_FGA).any():
        raise ErroValidacao(f"{nome}: partidas abaixo de MIN_FGA")

    # Os indicadores entram no modelo no lugar de rest_cat e precisam concordar com ele.
    soma = painel["rest_1"] + painel["rest_2"] + painel["rest_3p"]
    if (soma > 1).any() or ((soma == 0) != (painel["rest_cat"].astype(str) == "B2B")).any():
        raise ErroValidacao(f"{nome}: indicadores de descanso incoerentes com rest_cat")
    return painel


def _z_do_jogador(painel, desfecho):
    por_jogador = painel.groupby("player_id")[desfecho]
    return (painel[desfecho] - por_jogador.transform("mean")) / por_jogador.transform("std")


def triar(disputadas, painel):
    """Marca os suspeitos pelos limites suaves, sem excluir nada; um registro por suspeito.

    disputadas: log de jogadores padronizado, antes de qualquer filtro.
    """
    ordem = disputadas.sort_values(["player_id", "season", "game_data"])
    apos_zero = ordem.loc[
        ordem.groupby(["player_id", "season"])["min"].shift() == 0, ["player_id", "game_id"]
    ]
    chave = ["player_id", "game_id"]
    marcas = [
        (disputadas, disputadas["min"] == 0, "minuto_zero", "min"),
        (
            painel,
            painel.set_index(chave).index.isin(apos_zero.set_index(chave).index),
            "descanso_apos_minuto_zero",
            "dias_descanso",
        ),
        (painel, painel["efg"] > config.LIMITE_SUAVE_EFICIENCIA, "efg_acima_do_limite", "efg"),
        (painel, painel["ts"] > config.LIMITE_SUAVE_EFICIENCIA, "ts_acima_do_limite", "ts"),
        (
            painel,
            _z_do_jogador(painel, "efg").abs() > config.LIMITE_SUAVE_Z,
            "efg_atipica_do_jogador",
            "efg",
        ),
        (
            painel,
            _z_do_jogador(painel, "ts").abs() > config.LIMITE_SUAVE_Z,
            "ts_atipica_do_jogador",
            "ts",
        ),
        (painel, painel["afastamento_longo"] == 1, "afastamento_longo", "dias_descanso"),
    ]
    suspeitos = []
    for tabela, marca, tipo, coluna in marcas:
        diagnostico, tratamento = TRIAGEM[tipo]
        suspeitos.append(
            tabela.loc[marca, chave].assign(
                tipo=tipo,
                valor=tabela.loc[marca, coluna].astype(float),
                diagnostico=diagnostico,
                tratamento=tratamento,
            )
        )
    return pd.concat(suspeitos, ignore_index=True)


def resumir_triagem(suspeitos, painel):
    """Por tipo de suspeito: registros, quantos estão no painel, diagnóstico e tratamento."""
    no_painel = pd.MultiIndex.from_frame(painel[["player_id", "game_id"]])
    resumo = {}
    for tipo, (diagnostico, tratamento) in TRIAGEM.items():
        do_tipo = suspeitos[suspeitos["tipo"] == tipo]
        chaves = pd.MultiIndex.from_frame(do_tipo[["player_id", "game_id"]])
        resumo[tipo] = {
            "registros": int(len(do_tipo)),
            "no_painel": int(chaves.isin(no_painel).sum()),
            "diagnostico": diagnostico,
            "tratamento": tratamento,
        }
    return resumo
