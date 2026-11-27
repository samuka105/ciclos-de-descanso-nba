"""Coleta dos logs via nba_api e leitura verificada pelo manifesto.

Uso: python -m src.dados [--forcar]
"""

import argparse
import hashlib
import json
import sys
import time
from datetime import UTC, datetime

import pandas as pd

from src import config
from src.validacao import (
    ErroValidacao,
    validar_consistencia_entre_logs,
    validar_log_equipes,
    validar_log_jogadores,
)

TIPOS_LEITURA = {"SEASON_ID": str, "GAME_ID": str, "TEAM_ABBREVIATION": str}


def nome_arquivo(tipo, temporada):
    return f"{tipo}_{temporada}.csv"


def sha256(caminho):
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def baixar_log(temporada, jogador_ou_equipe):
    """Baixa o LeagueGameLog da temporada ('P' = jogadores, 'T' = equipes), com retentativas."""
    from nba_api.stats.endpoints import leaguegamelog

    for tentativa in range(1, config.TENTATIVAS_API + 1):
        try:
            resposta = leaguegamelog.LeagueGameLog(
                season=temporada,
                season_type_all_star=config.TIPO_TEMPORADA,
                player_or_team_abbreviation=jogador_ou_equipe,
                timeout=config.TIMEOUT_API,
            )
            return resposta.get_data_frames()[0]
        except Exception as erro:  # nba_api sem exceções próprias
            if tentativa == config.TENTATIVAS_API:
                raise ConnectionError(
                    f"falha ao baixar {temporada}/{jogador_ou_equipe} ({type(erro).__name__})"
                ) from erro
            espera = config.ESPERA_ENTRE_CHAMADAS * 2**tentativa
            print(
                f"  tentativa {tentativa} falhou ({type(erro).__name__}); "
                f"nova tentativa em {espera:.0f}s",
                file=sys.stderr,
            )
            time.sleep(espera)


def carregar_manifesto():
    if config.MANIFESTO_BRUTOS.exists():
        return json.loads(config.MANIFESTO_BRUTOS.read_text(encoding="utf-8"))
    return {"arquivos": {}}


def registrar_no_manifesto(manifesto, caminho, fonte):
    """Acrescenta ao manifesto a fonte, a data, o tamanho e o SHA-256 do arquivo."""
    manifesto["arquivos"][caminho.name] = {
        "fonte": fonte,
        "obtido_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "bytes": caminho.stat().st_size,
        "sha256": sha256(caminho),
    }


def salvar_manifesto(manifesto):
    config.MANIFESTO_BRUTOS.write_text(
        json.dumps(manifesto, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )


def coletar(forcar=False):
    """Baixa, valida e registra no manifesto os logs que faltam (todos, com forcar=True)."""
    config.BRUTOS.mkdir(parents=True, exist_ok=True)
    manifesto = carregar_manifesto()
    for temporada in config.TEMPORADAS:
        for tipo, codigo in [("jogadores", "P"), ("equipes", "T")]:
            caminho = config.BRUTOS / nome_arquivo(tipo, temporada)
            if caminho.exists() and not forcar:
                print(f"[ok] {caminho.name} já existe; mantido")
                continue
            print(f"[baixando] {temporada} / {tipo}")
            log = baixar_log(temporada, codigo)
            validar = validar_log_jogadores if tipo == "jogadores" else validar_log_equipes
            validar(log)
            
            log.to_csv(caminho, index=False, lineterminator="\n")
            fonte = (
                f"nba_api LeagueGameLog season={temporada} "
                f"season_type={config.TIPO_TEMPORADA} player_or_team={codigo}"
            )
            registrar_no_manifesto(manifesto, caminho, fonte)
            salvar_manifesto(manifesto)
            time.sleep(config.ESPERA_ENTRE_CHAMADAS)


def verificar_contra_manifesto():
    """Confere se cada arquivo bruto existe e tem o hash do manifesto; senão, ErroValidacao."""
    manifesto = carregar_manifesto()
    for temporada in config.TEMPORADAS:
        for tipo in ["jogadores", "equipes"]:
            nome = nome_arquivo(tipo, temporada)
            caminho = config.BRUTOS / nome
            if not caminho.exists():
                raise ErroValidacao(f"arquivo bruto ausente: {caminho}")
            registro = manifesto["arquivos"].get(nome)
            if registro is None:
                raise ErroValidacao(f"{nome} não consta do manifesto")
            if sha256(caminho) != registro["sha256"]:
                raise ErroValidacao(f"{nome}: hash diverge do manifesto")


def ler_brutos():
    """Brutos de todas as temporadas, conferidos e validados, em (jogadores, equipes)."""
    verificar_contra_manifesto()
    jogadores, equipes = [], []
    for temporada in config.TEMPORADAS:
        j = pd.read_csv(config.BRUTOS / nome_arquivo("jogadores", temporada), dtype=TIPOS_LEITURA)
        e = pd.read_csv(config.BRUTOS / nome_arquivo("equipes", temporada), dtype=TIPOS_LEITURA)
        # Temporada pelo nome do arquivo: o SEASON_ID ('22017') é um código interno da API.
        jogadores.append(validar_log_jogadores(j).assign(season=temporada))
        equipes.append(validar_log_equipes(e).assign(season=temporada))
    jogadores = pd.concat(jogadores, ignore_index=True)
    equipes = pd.concat(equipes, ignore_index=True)
    # Só no perfil real: a simulação não espelha as partidas entre adversários.
    if config.PERFIL == "real":
        validar_consistencia_entre_logs(jogadores, equipes)
    return jogadores, equipes


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--forcar", action="store_true", help="baixa de novo mesmo os arquivos já existentes"
    )
    args = parser.parse_args()
    if config.PERFIL != "real":
        print("O perfil 'exemplo' usa dados sintéticos: rode 'python -m src.simulacao'.")
        return 0
    try:
        coletar(forcar=args.forcar)
        verificar_contra_manifesto()
    except ConnectionError as erro:
        print(f"ERRO: {erro}", file=sys.stderr)
        return 1
    except ErroValidacao as erro:
        print(f"ERRO DE VALIDAÇÃO: {erro}", file=sys.stderr)
        return 2
    print("Coleta concluída e verificada contra o manifesto.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
