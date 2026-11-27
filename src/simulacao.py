"""Dados sintéticos no formato do LeagueGameLog, com efeitos conhecidos.

Uso: PERFIL=exemplo python -m src.simulacao [--equipes N] [--jogadores N]
"""

import argparse
import json
import sys

import numpy as np
import pandas as pd

from src import config, features
from src.dados import carregar_manifesto, nome_arquivo, registrar_no_manifesto, salvar_manifesto

# Efeitos verdadeiros (proporção).
VERDADE = {
    "efeito_descanso": {"1": 0.012, "2": 0.018, "3+": 0.015},  # vs. B2B
    "dp_inclinacao": 0.010,
    "dp_intercepto": 0.035,
    "efeito_casa": 0.010,
    "efeito_forca_adversario": -0.012,  # por dp de força
    "efeito_fim_temporada": -0.004,
    "media_efg": 0.530,
}

INICIOS = {
    "2017-18": "2017-10-17",
    "2018-19": "2018-10-16",
    "2019-20": "2019-10-22",
    "2020-21": "2020-12-22",
    "2021-22": "2021-10-19",
    "2022-23": "2022-10-18",
}
JOGOS_POR_TEMPORADA = {"2019-20": 72, "2020-21": 72}
# Intervalos entre jogos (1 = dias seguidos).
INTERVALOS = np.array([1, 2, 3, 4, 5])
PROB_INTERVALOS = np.array([0.18, 0.47, 0.22, 0.09, 0.04])


def _calendario(rng, temporada):
    n = JOGOS_POR_TEMPORADA.get(temporada, 82)
    passos = rng.choice(INTERVALOS, size=n - 1, p=PROB_INTERVALOS)
    if temporada == "2019-20":
        # Pausa de 2020 + 8 jogos na bolha.
        antes = n - 8
        datas_antes = np.cumsum(np.r_[0, passos[: antes - 1]])
        inicio = pd.Timestamp(INICIOS[temporada])
        primeira = inicio + pd.to_timedelta(datas_antes, unit="D")
        bolha = pd.Timestamp(config.INICIO_BOLHA) + pd.to_timedelta(
            np.cumsum(np.r_[0, rng.choice([1, 2], size=7, p=[0.3, 0.7])]), unit="D"
        )
        return primeira.append(bolha)
    deslocamentos = np.cumsum(np.r_[0, passos])
    return pd.Timestamp(INICIOS[temporada]) + pd.to_timedelta(deslocamentos, unit="D")


def simular(n_equipes=30, n_jogadores=13, semente=config.SEMENTE):
    """Logs sintéticos (jogadores, equipes), cada um num dicionário temporada -> DataFrame."""
    rng = np.random.default_rng(semente)
    siglas = [f"T{t:02d}" for t in range(n_equipes)]
    forca = rng.normal(0, 1, n_equipes)

    # Atributos fixos de cada atleta.
    n_atletas = n_equipes * n_jogadores
    intercepto = rng.normal(0, VERDADE["dp_intercepto"], n_atletas)
    inclinacao = rng.normal(0, VERDADE["dp_inclinacao"], (n_atletas, 3))
    fracao_3 = rng.uniform(0.15, 0.50, n_atletas)
    aproveit_lance_livre = rng.uniform(0.65, 0.90, n_atletas)
    titular = np.tile(np.arange(n_jogadores) < 8, n_equipes)

    logs_jog, logs_eq = {}, {}
    efeito = VERDADE["efeito_descanso"]
    for temporada in config.TEMPORADAS:
        ano = temporada[:4]
        linhas_j, linhas_e = [], []
        for t, sigla in enumerate(siglas):
            datas = _calendario(rng, temporada)
            for g, data in enumerate(datas):
                adv = rng.choice([x for x in range(n_equipes) if x != t])
                casa = rng.random() < 0.5
                p_vit = 1 / (1 + np.exp(-(forca[t] - forca[adv] + (0.2 if casa else -0.2))))
                wl = "W" if rng.random() < p_vit else "L"
                matchup = f"{sigla} vs. {siglas[adv]}" if casa else f"{sigla} @ {siglas[adv]}"
                game_id = f"002{ano[2:]}{t:02d}{g:03d}"
                comum = {
                    "SEASON_ID": f"2{ano}",
                    "TEAM_ID": 1610612700 + t,
                    "TEAM_ABBREVIATION": sigla,
                    "TEAM_NAME": f"Equipe {sigla}",
                    "GAME_ID": game_id,
                    "GAME_DATE": data.strftime("%Y-%m-%d"),
                    "MATCHUP": matchup,
                    "WL": wl,
                }
                linhas_e.append(dict(comum))
                equipe_em_b2b = g > 0 and (data - datas[g - 1]).days == 1
                for j in range(n_jogadores):
                    atleta = t * n_jogadores + j
                    # Titulares poupados em B2B fazem o descanso do jogador diferir do da equipe.
                    p_ausente = 0.05 + (0.15 if (titular[atleta] and equipe_em_b2b) else 0)
                    if rng.random() < p_ausente:
                        continue
                    minutos = max(1.0, rng.normal(31, 4) if titular[atleta] else rng.normal(13, 5))
                    linhas_j.append(
                        {
                            **comum,
                            "PLAYER_ID": 200000 + atleta,
                            "PLAYER_NAME": f"Jogador {atleta:04d}",
                            "_atleta": atleta,
                            "MIN": round(minutos),
                            "_forca_adv": forca[adv],
                            "_casa": int(casa),
                            "_jogo": g,
                            "_jogos_temporada": len(datas),
                        }
                    )
        partidas = pd.DataFrame(linhas_j)
        partidas["game_data"] = pd.to_datetime(partidas["GAME_DATE"])
        partidas = partidas.sort_values(["PLAYER_ID", "game_data"])
        dias = features.calcular_dias_descanso(partidas, ["PLAYER_ID"])
        ciclo = features.categorizar_descanso(dias)
        atletas = partidas["_atleta"].to_numpy()
        efeito_ciclo = np.zeros(len(partidas))
        for k, rotulo in enumerate(config.CATEGORIAS_DESCANSO[1:]):
            marca = (ciclo == rotulo).to_numpy()
            efeito_ciclo[marca] += efeito[rotulo] + inclinacao[atletas[marca], k]
        fim = (partidas["_jogo"] / partidas["_jogos_temporada"] > 2 / 3).to_numpy()
        media = (
            VERDADE["media_efg"]
            + intercepto[atletas]
            + efeito_ciclo
            + VERDADE["efeito_casa"] * partidas["_casa"].to_numpy()
            + VERDADE["efeito_forca_adversario"] * partidas["_forca_adv"].to_numpy()
            + VERDADE["efeito_fim_temporada"] * fim
        )

        # Arremessos com p3 = 0,7 x p2, de modo que E[eFG%] = media.
        fga = rng.poisson(partidas["MIN"].to_numpy() * 0.42)
        fg3a = rng.binomial(fga, fracao_3[atletas])
        p2 = np.clip(media / (1 + 0.05 * fracao_3[atletas]), 0.05, 0.95)
        fg3m = rng.binomial(fg3a, 0.7 * p2)
        fg2m = rng.binomial(fga - fg3a, p2)
        fta = rng.poisson(0.22 * fga)
        ftm = rng.binomial(fta, aproveit_lance_livre[atletas])
        partidas = partidas.assign(
            FGM=fg2m + fg3m,
            FGA=fga,
            FG3M=fg3m,
            FG3A=fg3a,
            FTM=ftm,
            FTA=fta,
            PTS=2 * fg2m + 3 * fg3m + ftm,
        )
        colunas = [
            "SEASON_ID",
            "PLAYER_ID",
            "PLAYER_NAME",
            "TEAM_ID",
            "TEAM_ABBREVIATION",
            "TEAM_NAME",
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
        logs_jog[temporada] = partidas[colunas].sort_values(["GAME_DATE", "GAME_ID", "PLAYER_ID"])
        logs_eq[temporada] = pd.DataFrame(linhas_e)
    return logs_jog, logs_eq


def main():
    """Grava os logs sintéticos e verdade.json; só roda no perfil 'exemplo'."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--equipes", type=int, default=30)
    parser.add_argument("--jogadores", type=int, default=13, help="atletas por equipe")
    args = parser.parse_args()
    if config.PERFIL != "exemplo":
        # Não grava sintéticos na pasta real.
        print("Recusado: rode com PERFIL=exemplo.", file=sys.stderr)
        return 1

    config.BRUTOS.mkdir(parents=True, exist_ok=True)
    jogadores, equipes = simular(args.equipes, args.jogadores)
    manifesto = carregar_manifesto()
    for temporada in config.TEMPORADAS:
        for tipo, log in [("jogadores", jogadores[temporada]), ("equipes", equipes[temporada])]:
            caminho = config.BRUTOS / nome_arquivo(tipo, temporada)
            log.to_csv(caminho, index=False, lineterminator="\n")
            registrar_no_manifesto(manifesto, caminho, f"simulacao semente={config.SEMENTE}")
    salvar_manifesto(manifesto)
    verdade = {
        **VERDADE,
        "semente": config.SEMENTE,
        "equipes": args.equipes,
        "jogadores_por_equipe": args.jogadores,
    }
    (config.BRUTOS.parent / "verdade.json").write_text(
        json.dumps(verdade, indent=2), encoding="utf-8"
    )
    print(f"Dados sintéticos gravados em {config.BRUTOS.relative_to(config.RAIZ)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
