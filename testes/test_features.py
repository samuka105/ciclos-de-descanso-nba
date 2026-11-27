import numpy as np
import pandas as pd
import pytest

from src import features


def _partidas(dias, unidade="A", temporada="2017-18"):
    return pd.DataFrame(
        {
            "player_id": unidade,
            "season": temporada,
            "game_data": pd.to_datetime("2017-10-01") + pd.to_timedelta(dias, unit="D"),
        }
    )


def test_dias_descanso_em_caso_calculado_a_mao():
    """Dias 0,1,3,6,7 -> NaN,0,1,2,0."""
    partidas = _partidas([0, 1, 3, 6, 7])
    dias = features.calcular_dias_descanso(partidas, ["player_id", "season"])
    assert np.isnan(dias.iloc[0])
    assert dias.iloc[1:].tolist() == [0, 1, 2, 0]


def test_dias_descanso_mantem_o_indice():
    partidas = _partidas([3, 0, 1])
    dias = features.calcular_dias_descanso(partidas, ["player_id", "season"])
    assert dias.iloc[0] == 1 and np.isnan(dias.iloc[1]) and dias.iloc[2] == 0


def test_descanso_nao_atravessa_temporadas():
    """1ª partida da temporada é NaN."""
    partidas = pd.concat(
        [_partidas([0, 2]), _partidas([400, 401], temporada="2018-19")], ignore_index=True
    )
    dias = features.calcular_dias_descanso(partidas, ["player_id", "season"])
    assert np.isnan(dias.iloc[0]) and np.isnan(dias.iloc[2])
    assert dias.iloc[1] == 1 and dias.iloc[3] == 0


def test_duas_partidas_na_mesma_data_e_erro():
    with pytest.raises(ValueError):
        features.calcular_dias_descanso(_partidas([0, 0]), ["player_id", "season"])


def test_poupado_nao_fica_em_b2b():
    """Atleta poupado: B2B para a equipe, 1 dia para ele."""
    equipe = _partidas([0, 1, 2], unidade="EQ")
    atleta = _partidas([0, 2], unidade="J1")
    desc_equipe = features.calcular_dias_descanso(equipe, ["player_id", "season"])
    desc_atleta = features.calcular_dias_descanso(atleta, ["player_id", "season"])
    assert desc_equipe.iloc[2] == 0
    assert desc_atleta.iloc[1] == 1


@pytest.mark.parametrize("dias, esperado", [(0, "B2B"), (1, "1"), (2, "2"), (3, "3+"), (12, "3+")])
def test_categorias_de_descanso(dias, esperado):
    assert str(features.categorizar_descanso(pd.Series([dias])).iloc[0]) == esperado


def test_descanso_ausente_continua_ausente():
    assert features.categorizar_descanso(pd.Series([np.nan])).isna().all()


def test_indicadores_tem_b2b_como_referencia():
    cat = features.categorizar_descanso(pd.Series([0, 1, 2, 5]))
    ind = features.indicadores_descanso(cat)
    assert ind.to_numpy().tolist() == [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]


def test_efg_em_caso_conhecido():
    """(5 + 0,5 x 2) / 10 = 0,6."""
    efg = features.calcular_efg(pd.Series([5]), pd.Series([2]), pd.Series([10]))
    assert efg.iloc[0] == pytest.approx(0.6)


def test_efg_sem_tentativas_e_ausente():
    efg = features.calcular_efg(pd.Series([0]), pd.Series([0]), pd.Series([0]))
    assert np.isnan(efg.iloc[0])


def test_ts_em_caso_conhecido():
    """20 / (2 x (10 + 0,44 x 5)) = 0,8197."""
    ts = features.calcular_ts(pd.Series([20]), pd.Series([10]), pd.Series([5]))
    assert ts.iloc[0] == pytest.approx(20 / (2 * 12.2))


def test_mando_e_adversario_a_partir_do_matchup():
    matchup = pd.Series(["LAL vs. BOS", "LAL @ BOS"])
    assert features.jogo_em_casa(matchup).tolist() == [1, 0]
    assert features.adversario(matchup).tolist() == ["BOS", "BOS"]


def test_matchup_em_formato_inesperado_e_erro():
    with pytest.raises(ValueError):
        features.jogo_em_casa(pd.Series(["LAL x BOS"]))


def test_minutos_em_texto_e_numero():
    minutos = features.converter_minutos(pd.Series(["31:30", 20, "0:45"], dtype=object))
    assert minutos.tolist() == pytest.approx([31.5, 20.0, 0.75])


def test_aproveitamento_por_equipe_e_temporada():
    equipes = pd.DataFrame(
        {
            "season": ["s"] * 4,
            "TEAM_ABBREVIATION": ["A", "A", "A", "B"],
            "WL": ["W", "W", "L", "L"],
        }
    )
    win = features.aproveitamento(equipes).set_index("team")["win_pct"]
    assert win["A"] == pytest.approx(2 / 3) and win["B"] == 0


def test_periodo_da_temporada_em_tercos():
    limites = pd.DataFrame(
        {"inicio": [pd.Timestamp("2017-10-01")], "fim": [pd.Timestamp("2018-04-08")]}, index=["s"]
    )
    datas = pd.to_datetime(pd.Series(["2017-10-01", "2018-01-04", "2018-04-08"]))
    periodo = features.periodo_temporada(datas, pd.Series(["s"] * 3), limites)
    assert periodo.astype(str).tolist() == ["inicio", "meio", "fim"]
