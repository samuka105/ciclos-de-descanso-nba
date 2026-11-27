"""Constrói o painel analítico (jogador x partida) e o fluxo de exclusões."""

import json
import sys

import pandas as pd

from src import config, features
from src.dados import ler_brutos
from src.validacao import (
    COLUNAS_PAINEL,
    ErroValidacao,
    resumir_triagem,
    triar,
    validar_painel,
)


def _padronizar_jogadores(jogadores):
    """Renomeia e tipifica o log de jogadores."""
    return pd.DataFrame(
        {
            "player_id": jogadores["PLAYER_ID"].astype(int),
            "player_nome": jogadores["PLAYER_NAME"].astype(str),
            "season": jogadores["season"].astype(str),
            "game_id": jogadores["GAME_ID"].astype(str),
            "game_data": pd.to_datetime(jogadores["GAME_DATE"]),
            "team": jogadores["TEAM_ABBREVIATION"].astype(str),
            "matchup": jogadores["MATCHUP"].astype(str),
            "min": features.converter_minutos(jogadores["MIN"]),
            "fgm": jogadores["FGM"].astype(int),
            "fga": jogadores["FGA"].astype(int),
            "fg3m": jogadores["FG3M"].astype(int),
            "fta": jogadores["FTA"].astype(int),
            "pts": jogadores["PTS"].astype(int),
        }
    )


def _calendario_equipes(equipes):
    """Uma linha por equipe e partida, com dias_descanso_equipe."""
    calendario = pd.DataFrame(
        {
            "season": equipes["season"].astype(str),
            "team": equipes["TEAM_ABBREVIATION"].astype(str),
            "game_id": equipes["GAME_ID"].astype(str),
            "game_data": pd.to_datetime(equipes["GAME_DATE"]),
        }
    )
    calendario["dias_descanso_equipe"] = features.calcular_dias_descanso(
        calendario, ["team", "season"]
    )
    return calendario


def construir_painel(jogadores, equipes):
    """Devolve (painel, relatório da construção, suspeitos); os logs já chegam validados."""
    relatorio = {"etapas": []}

    def registrar(etapa, partidas):
        relatorio["etapas"].append(
            {
                "etapa": etapa,
                "observacoes": int(len(partidas)),
                "jogadores": int(partidas["player_id"].nunique()),
                "jogador_temporadas": int(
                    partidas[["player_id", "season"]].drop_duplicates().shape[0]
                ),
            }
        )

    partidas = _padronizar_jogadores(jogadores)
    registrar("log bruto (partidas disputadas)", partidas)

    # 1. Descanso antes de qualquer filtro: partida com poucos arremessos também foi disputada.
    partidas["dias_descanso"] = features.calcular_dias_descanso(partidas, ["player_id", "season"])
    disputadas = partidas  # a triagem também olha as partidas que os filtros tiram

    # 2. Critério de inclusão, por jogador-temporada.
    por_temporada = partidas.groupby(["player_id", "season"]).agg(
        jogos=("game_id", "size"), media_min=("min", "mean")
    )
    elegiveis = por_temporada[
        (por_temporada["jogos"] >= config.MIN_JOGOS)
        & (por_temporada["media_min"] >= config.MIN_MINUTOS)
    ].index
    partidas = (
        partidas.set_index(["player_id", "season"])
        .loc[lambda tabela: tabela.index.isin(elegiveis)]
        .reset_index()
    )
    registrar(
        f"jogador-temporada com >= {config.MIN_JOGOS} jogos e >= {config.MIN_MINUTOS:g} min/jogo",
        partidas,
    )

    # 3. Sem partida anterior, o descanso da primeira é indefinido.
    partidas = partidas[partidas["dias_descanso"].notna()].copy()
    partidas["dias_descanso"] = partidas["dias_descanso"].astype(int)
    registrar("exclui a primeira partida de cada temporada", partidas)

    # 4. Desfechos e mínimo de arremessos (MIN_FGA).
    partidas["efg"] = features.calcular_efg(partidas["fgm"], partidas["fg3m"], partidas["fga"])
    partidas["ts"] = features.calcular_ts(partidas["pts"], partidas["fga"], partidas["fta"])
    partidas = partidas[partidas["fga"] >= config.MIN_FGA].copy()
    registrar(f"partidas com >= {config.MIN_FGA} tentativas de quadra", partidas)

    # 5. Ciclos de descanso; afastamento_longo separa esses retornos na sensibilidade.
    partidas["rest_cat"] = features.categorizar_descanso(partidas["dias_descanso"])
    partidas = pd.concat([partidas, features.indicadores_descanso(partidas["rest_cat"])], axis=1)
    partidas["afastamento_longo"] = (
        partidas["dias_descanso"] > config.LIMITE_AFASTAMENTO_LONGO
    ).astype(int)

    # 6. Controles LOCAL, QUAL e PER.
    partidas["is_home"] = features.jogo_em_casa(partidas["matchup"])
    partidas["opponent"] = features.adversario(partidas["matchup"])
    adversarios = features.aproveitamento(equipes).rename(columns={"team": "opponent"})
    partidas = partidas.merge(
        adversarios, on=["season", "opponent"], how="left", validate="many_to_one"
    )
    if partidas["win_pct"].isna().any():
        faltam = partidas.loc[partidas["win_pct"].isna(), ["season", "opponent"]].drop_duplicates()
        raise ErroValidacao(f"adversários sem aproveitamento calculado: {faltam.values.tolist()}")
    partidas["opp_quality"] = partidas["win_pct"] - 0.5

    calendario = _calendario_equipes(equipes)
    limites = calendario.groupby("season")["game_data"].agg(inicio="min", fim="max")
    partidas["season_period"] = features.periodo_temporada(
        partidas["game_data"], partidas["season"], limites
    )

    # 7. Marca 2019-20 e 2020-21 para a análise de sensibilidade.
    partidas["temporada_atipica"] = partidas["season"].isin(config.TEMPORADAS_ATIPICAS).astype(int)

    # 8. Descanso pela equipe: fora do modelo; mostra quantas partidas mudam de ciclo.
    partidas = partidas.merge(
        calendario[["season", "team", "game_id", "dias_descanso_equipe"]],
        on=["season", "team", "game_id"],
        how="left",
        validate="many_to_one",
    )
    partidas["rest_cat_equipe"] = features.categorizar_descanso(partidas["dias_descanso_equipe"])

    colunas_equipe = ["dias_descanso_equipe", "rest_cat_equipe"]
    painel = (
        partidas[COLUNAS_PAINEL + colunas_equipe]
        .sort_values(["player_id", "game_data"])
        .reset_index(drop=True)
    )
    validar_painel(painel)

    comparaveis = painel["rest_cat_equipe"].notna()
    relatorio["descanso_jogador_vs_equipe"] = {
        "partidas_comparaveis": int(comparaveis.sum()),
        "categoria_diferente": int(
            (
                painel.loc[comparaveis, "rest_cat"].astype(str)
                != painel.loc[comparaveis, "rest_cat_equipe"].astype(str)
            ).sum()
        ),
    }


    relatorio["distribuicao_descanso"] = {
        str(k): int(v) for k, v in painel["rest_cat"].value_counts().sort_index().items()
    }
    relatorio["afastamentos_longos"] = int(painel["afastamento_longo"].sum())
    relatorio["temporadas"] = {
        str(k): int(v) for k, v in painel["season"].value_counts().sort_index().items()
    }

    # Um erro para o pipeline antes
    # daqui, e o pipeline nunca corrige nem exclui por erro -> daí os zeros.
    suspeitos = triar(disputadas, painel)
    relatorio["limpeza"] = {
        "registros_conferidos": {
            "log de jogadores": int(len(jogadores)),
            "log de equipes": int(len(equipes)),
            "painel analítico": int(len(painel)),
        },
        "erros": 0,
        "corrigidos": 0,
        "excluidos_por_erro": 0,
        "suspeitos": resumir_triagem(suspeitos, painel),
    }
    return painel, relatorio, suspeitos


def main():
    try:
        jogadores, equipes = ler_brutos()
        painel, relatorio, suspeitos = construir_painel(jogadores, equipes)
    except ErroValidacao as erro:
        print(f"ERRO DE VALIDAÇÃO: {erro}", file=sys.stderr)
        return 2
    config.PROCESSADOS.mkdir(parents=True, exist_ok=True)
    painel.to_parquet(config.PAINEL, index=False)
    config.RELATORIO_CONSTRUCAO.write_text(
        json.dumps(relatorio, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    suspeitos.to_csv(config.TRIAGEM, index=False)
    for etapa in relatorio["etapas"]:
        print(
            f"  {etapa['observacoes']:>7} obs. | {etapa['jogadores']:>4} jogadores | "
            f"{etapa['etapa']}"
        )
    print(f"Painel gravado em {config.PAINEL.relative_to(config.RAIZ)}")
    print(
        f"Triagem: {len(suspeitos)} valores suspeitos marcados e mantidos "
        f"({config.TRIAGEM.relative_to(config.RAIZ)})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
