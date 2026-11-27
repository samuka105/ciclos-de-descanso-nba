import sys
import types

import pytest

from src import config, dados, simulacao
from src.simulacao import simular
from src.validacao import ErroValidacao


def test_sem_espera_depois_da_ultima_tentativa(monkeypatch):
    def portal_fora_do_ar(**_):
        raise TimeoutError("sem resposta")

    endpoints = types.ModuleType("nba_api.stats.endpoints")
    endpoints.leaguegamelog = types.SimpleNamespace(LeagueGameLog=portal_fora_do_ar)
    monkeypatch.setitem(sys.modules, "nba_api.stats.endpoints", endpoints)
    esperas = []
    monkeypatch.setattr(dados.time, "sleep", esperas.append)
    with pytest.raises(ConnectionError, match="TimeoutError"):
        dados.baixar_log("2017-18", "P")
    assert esperas == [3, 6, 12, 24]


def test_bruto_alterado_e_recusado(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "BRUTOS", tmp_path)
    monkeypatch.setattr(config, "MANIFESTO_BRUTOS", tmp_path / "manifesto.json")
    monkeypatch.setattr(config, "TEMPORADAS", ["2017-18"])
    manifesto = {"arquivos": {}}
    for tipo in ["jogadores", "equipes"]:
        caminho = tmp_path / dados.nome_arquivo(tipo, "2017-18")
        caminho.write_bytes(b"GAME_ID,PTS\n0021700001,10\n")
        dados.registrar_no_manifesto(manifesto, caminho, "teste")
    dados.salvar_manifesto(manifesto)
    dados.verificar_contra_manifesto()

    caminho.write_bytes(b"GAME_ID,PTS\n0021700001,11\n")
    with pytest.raises(ErroValidacao, match="hash diverge"):
        dados.verificar_contra_manifesto()


def test_coleta_grava_csv_sem_crlf(tmp_path, monkeypatch):
    jogadores, equipes = simular(n_equipes=2, n_jogadores=3, semente=1)
    logs = {"P": jogadores["2017-18"], "T": equipes["2017-18"]}
    monkeypatch.setattr(config, "BRUTOS", tmp_path)
    monkeypatch.setattr(config, "MANIFESTO_BRUTOS", tmp_path / "manifesto.json")
    monkeypatch.setattr(config, "TEMPORADAS", ["2017-18"])
    monkeypatch.setattr(dados, "baixar_log", lambda _temporada, codigo: logs[codigo])
    monkeypatch.setattr(dados.time, "sleep", lambda _: None)
    dados.coletar()
    for arquivo in tmp_path.glob("*.csv"):
        assert b"\r\n" not in arquivo.read_bytes(), arquivo.name


def test_simulacao_grava_csv_sem_crlf(tmp_path, monkeypatch):
    brutos = tmp_path / "brutos"
    monkeypatch.setattr(config, "PERFIL", "exemplo")
    monkeypatch.setattr(config, "RAIZ", tmp_path)
    monkeypatch.setattr(config, "BRUTOS", brutos)
    monkeypatch.setattr(config, "MANIFESTO_BRUTOS", brutos / "manifesto.json")
    monkeypatch.setattr(config, "TEMPORADAS", ["2017-18"])
    monkeypatch.setattr(sys, "argv", ["simulacao", "--equipes", "2", "--jogadores", "3"])
    assert simulacao.main() == 0
    arquivos = sorted(brutos.glob("*.csv"))
    assert len(arquivos) == 2
    for arquivo in arquivos:
        assert b"\r\n" not in arquivo.read_bytes(), arquivo.name
