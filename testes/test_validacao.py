import pandas as pd
import pytest

from src import config
from src.validacao import (
    TRIAGEM,
    ErroValidacao,
    triar,
    validar_consistencia_entre_logs,
    validar_log_jogadores,
    validar_painel,
)


def test_log_sem_coluna_obrigatoria_e_rejeitado(brutos_sinteticos):
    jogadores, _ = brutos_sinteticos
    with pytest.raises(ErroValidacao, match="colunas ausentes"):
        validar_log_jogadores(jogadores.drop(columns="FGA"))


def test_log_com_duplicata_e_rejeitado(brutos_sinteticos):
    jogadores, _ = brutos_sinteticos
    with pytest.raises(ErroValidacao, match="duplicados"):
        validar_log_jogadores(pd.concat([jogadores, jogadores.head(1)]))


def test_log_com_fgm_maior_que_fga_e_rejeitado(brutos_sinteticos):
    jogadores, _ = brutos_sinteticos
    corrompido = jogadores.copy()
    corrompido.loc[corrompido.index[0], "FGM"] = corrompido.loc[corrompido.index[0], "FGA"] + 1
    with pytest.raises(ErroValidacao, match="FGM maior que FGA"):
        validar_log_jogadores(corrompido)


def test_log_com_pts_incoerente_e_rejeitado(brutos_sinteticos):
    jogadores, _ = brutos_sinteticos
    corrompido = jogadores.copy()
    corrompido.loc[corrompido.index[0], "PTS"] += 1
    with pytest.raises(ErroValidacao, match="PTS diferente"):
        validar_log_jogadores(corrompido)


def _uma_partida():
    jogadores = pd.DataFrame(
        {
            "GAME_ID": ["1", "1", "1"],
            "TEAM_ABBREVIATION": ["A", "A", "B"],
            "PTS": [10, 5, 7],
            "FGM": [4, 2, 3],
            "FGA": [8, 5, 6],
        }
    )
    equipes = pd.DataFrame(
        {
            "GAME_ID": ["1", "1"],
            "TEAM_ABBREVIATION": ["A", "B"],
            "WL": ["W", "L"],
            "PTS": [15, 7],
            "FGM": [6, 3],
            "FGA": [13, 6],
        }
    )
    return jogadores, equipes


def test_logs_coerentes_entre_si_passam():
    validar_consistencia_entre_logs(*_uma_partida())


def test_soma_dos_jogadores_difere_da_equipe():
    jogadores, equipes = _uma_partida()
    equipes.loc[0, "PTS"] = 16
    with pytest.raises(ErroValidacao, match="soma dos jogadores"):
        validar_consistencia_entre_logs(jogadores, equipes)


def test_partida_com_dois_vencedores_e_rejeitada():
    jogadores, equipes = _uma_partida()
    equipes["WL"] = "W"
    with pytest.raises(ErroValidacao, match="um vencedor"):
        validar_consistencia_entre_logs(jogadores, equipes)


def test_painel_valido_passa(painel_sintetico):
    painel, _ = painel_sintetico
    validar_painel(painel)


def test_painel_com_efg_impossivel_e_rejeitado(painel_sintetico):
    painel, _ = painel_sintetico
    corrompido = painel.copy()
    corrompido.loc[0, "efg"] = 1.8
    with pytest.raises(ErroValidacao, match="efg fora do intervalo"):
        validar_painel(corrompido)


def test_painel_com_indicador_incoerente_e_rejeitado(painel_sintetico):
    painel, _ = painel_sintetico
    corrompido = painel.copy()
    linha = corrompido.index[corrompido["rest_cat"].astype(str) == "B2B"][0]
    corrompido.loc[linha, "rest_1"] = 1
    with pytest.raises(ErroValidacao, match="incoerentes"):
        validar_painel(corrompido)


def test_painel_respeita_criterios_de_inclusao(painel_sintetico, brutos_sinteticos):
    painel, _ = painel_sintetico
    jogadores, _ = brutos_sinteticos
    resumo = jogadores.groupby(["PLAYER_ID", "season"]).agg(
        jogos=("GAME_ID", "size"), minutos=("MIN", "mean")
    )
    pares = painel[["player_id", "season"]].drop_duplicates()
    for jogador, temporada in pares.itertuples(index=False):
        linha = resumo.loc[(jogador, temporada)]
        assert linha["jogos"] >= config.MIN_JOGOS
        assert linha["minutos"] >= config.MIN_MINUTOS


def test_filtrar_so_reduz_observacoes(painel_sintetico):
    painel, relatorio = painel_sintetico
    contagens = [e["observacoes"] for e in relatorio["etapas"]]
    assert contagens == sorted(contagens, reverse=True)
    _, inclusao, sem_primeira, final = relatorio["etapas"]
    assert sem_primeira["observacoes"] == inclusao["observacoes"] - inclusao["jogador_temporadas"]
    assert final["observacoes"] == len(painel)


def test_dicionario_bate_com_o_painel(painel_sintetico):
    dicionario = pd.read_csv(config.REFERENCIAS / "dicionario-de-dados.csv")
    painel, _ = painel_sintetico
    assert set(dicionario["coluna"]) == set(painel.columns)


def test_triagem_marca_sem_excluir(construcao_sintetica):
    """Todo suspeito tem diagnóstico e tratamento definidos e continua no painel."""
    painel, relatorio, suspeitos = construcao_sintetica
    assert set(suspeitos["tipo"]) <= set(TRIAGEM)
    assert set(relatorio["limpeza"]["suspeitos"]) == set(TRIAGEM)
    do_painel = suspeitos[suspeitos["tipo"] != "minuto_zero"]
    chaves = pd.MultiIndex.from_frame(painel[["player_id", "game_id"]])
    assert pd.MultiIndex.from_frame(do_painel[["player_id", "game_id"]]).isin(chaves).all()


def test_triagem_marca_eficiencia_acima_do_limite(painel_sintetico):
    painel, _ = painel_sintetico
    alterado = painel.copy()
    alterado.loc[0, "efg"] = 1.2
    suspeitos = triar(alterado, alterado)
    marcados = suspeitos[suspeitos["tipo"] == "efg_acima_do_limite"]
    assert alterado.loc[0, "game_id"] in set(marcados["game_id"])
