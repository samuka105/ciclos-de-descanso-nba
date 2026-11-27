"""Caminhos e parâmetros do estudo. Variável de ambiente PERFIL: 'real' ou 'exemplo'."""

import os
from pathlib import Path

# Rodar em qualquer pasta sem editar
RAIZ = Path(__file__).resolve().parents[1]
PERFIL = os.environ.get("PERFIL", "real")
if PERFIL not in {"real", "exemplo"}:
    raise ValueError(f"PERFIL inválido: {PERFIL!r} (use 'real' ou 'exemplo')")


def _pasta(nome):
    """RAIZ/nome; no perfil 'exemplo', RAIZ/nome/exemplo, para não misturar sintéticos e reais."""
    return RAIZ / nome if PERFIL == "real" else RAIZ / nome / "exemplo"


BRUTOS = _pasta("dados") / "brutos"
PROCESSADOS = _pasta("dados") / "processados"
MODELOS = _pasta("modelos")
RELATORIOS = _pasta("relatorios")
FIGURAS = RELATORIOS / "figuras"
TABELAS = RELATORIOS / "tabelas"
REFERENCIAS = RAIZ / "referencias"

MANIFESTO_BRUTOS = BRUTOS / "manifesto.json"
PAINEL = PROCESSADOS / "painel.parquet"
RELATORIO_CONSTRUCAO = PROCESSADOS / "relatorio_construcao.json"
TRIAGEM = PROCESSADOS / "triagem.csv"
RESULTADOS = RELATORIOS / "resultados.json"

SEMENTE = 20260901  # etapa aleatória

TEMPORADAS = ["2017-18", "2018-19", "2019-20", "2020-21", "2021-22", "2022-23"]
TIPO_TEMPORADA = "Regular Season"

# O portal da NBA recusa com frequência chamadas seguidas.Tratamento de acordo.
TIMEOUT_API = 60  
TENTATIVAS_API = 5  
ESPERA_ENTRE_CHAMADAS = 1.5  

# Um jogador só entra numa temporada se atingir os dois mínimos.
MIN_JOGOS = 50
MIN_MINUTOS = 20.0  # média por jogo

# Ciclos de descanso 
CATEGORIAS_DESCANSO = ["B2B", "1", "2", "3+"] 
LIMITE_AFASTAMENTO_LONGO = 10  

# Abaixo disso, eFG% e TS% de uma partida são quase só acaso, e o MixedLM não aceita pesos

MIN_FGA = 5  # Field Goal Attempts para eFG% e TS% de uma partida


PERIODOS = ["inicio", "meio", "fim"]  

INICIO_BOLHA = "2020-07-30"  
TEMPORADAS_ATIPICAS = ["2019-20", "2020-21"] 

# Limites suaves de da referência metodológica
LIMITE_SUAVE_EFICIENCIA = 1.0  # eFG% ou TS% acima de 100%
LIMITE_SUAVE_Z = 3.0  # distância à média do próprio jogador, em desvios-padrão

DESFECHOS = {"efg": "eFG%", "ts": "TS%"}

METODOS_OTIMIZACAO = ["lbfgs", "bfgs", "powell"]

METODOS_COM_MASCARA = ["lbfgs", "bfgs"]
MAX_ITERACOES = 2000

# Ajuste singular.
TOL_VARIANCIA_RELATIVA = 1e-4  # fração da variância residual
TOL_CORRELACAO = 0.99
NIVEL_CONFIANCA = 0.95
