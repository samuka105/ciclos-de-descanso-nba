# Ciclos de descanso e eficiência de arremesso na NBA

Pipeline em Python que estima como o descanso entre partidas se associa à eficiência de
arremesso de cada jogador da NBA, nas temporadas regulares de 2017-18 a 2022-23.

O descanso é contado em dias sem jogar entre duas partidas do mesmo jogador e agrupado em quatro
ciclos: back-to-back (B2B, dias seguidos), 1 dia, 2 dias e 3 ou mais dias. A eficiência é medida
pela eFG% (aproveitamento efetivo de quadra) e pela TS% (aproveitamento real, que inclui os
lances livres).

O modelo é linear misto, com intercepto e inclinações aleatórias por jogador. Ele estima o efeito
médio de cada ciclo em relação ao B2B e o quanto esse efeito varia entre jogadores, controlando o
local do jogo, a qualidade do adversário e o período da temporada.

Um único comando baixa os dados, monta o painel, ajusta os modelos e gera tabelas e figuras.

## Requisitos

- Python 3.11 ou superior
- Internet, para baixar os dados do portal de estatísticas da NBA
- `make` (opcional)

## Instalação

Depois de clonar o repositório, crie um ambiente virtual na pasta dele:

```bash
python -m venv .venv
```

Ative o ambiente virtual:

- Windows: `.venv\Scripts\activate`
- Linux e macOS: `source .venv/bin/activate`

Instale as dependências, com as versões fixadas:

```bash
pip install -r requirements.txt
```

## Uso

```bash
python -m pytest                  # testes
python -m src.pipeline exemplo    # pipeline completo com dados sintéticos, sem internet
python -m src.pipeline tudo       # pipeline completo com os dados reais da NBA
```

| Comando | O que faz |
|---|---|
| `python -m src.pipeline tudo` | coleta, painel, modelos, tabelas e figuras |
| `python -m src.pipeline dados` | coleta e painel |
| `python -m src.pipeline analise` | modelos, tabelas e figuras (exige o painel) |
| `python -m src.pipeline exemplo` | tudo, com dados sintéticos gravados em pastas `exemplo/` |
| `python -m src.pipeline limpar` | apaga o que o pipeline recria; os dados brutos ficam |

Com `make`, os mesmos alvos: `make tudo`, `make dados`, `make analise`, `make exemplo`,
`make limpar`, além de `make testes` e `make estilo` (verificação de estilo com o `ruff`).

O passo a passo, com o que cada etapa faz, está em [docs/reproducao.md](docs/reproducao.md).

## Resultados

Depois de `python -m src.pipeline tudo`:

| Onde | O quê |
|---|---|
| `relatorios/tabelas/` | tabelas em CSV e LaTeX e `numeros.tex`, com os números em macros LaTeX |
| `relatorios/figuras/` | figuras em PNG |
| `relatorios/resultados.json` | todos os números dos modelos |
| `dados/processados/` | painel analítico, contagem de cada etapa e valores suspeitos marcados |
| `modelos/` | resumo de cada ajuste, resíduos e efeitos por jogador |

O notebook [notebook/pipeline_dados_modelo_resultados.ipynb](notebook/pipeline_dados_modelo_resultados.ipynb)
mostra essas saídas em sequência, sem refazer nenhum cálculo. Para abri-lo, instale o Jupyter
(`pip install jupyterlab`) ou use um editor com suporte a notebooks e o pacote `ipykernel`.

## Dados

Os dados vêm do endpoint `LeagueGameLog` da biblioteca [`nba_api`](https://github.com/swar/nba_api):
um arquivo de jogadores e um de equipes por temporada, 12 no total. Os arquivos brutos ficam fora
do git, em respeito aos termos de uso da NBA.

Na primeira coleta, o pipeline cria `dados/brutos/manifesto.json`, com a origem, a data, o
tamanho e o hash SHA-256 de cada arquivo. Antes de cada uso, os arquivos são conferidos contra
esse manifesto.

## Estrutura

```
src/
  config.py         caminhos e parâmetros (único lugar onde são definidos)
  dados.py          coleta pela nba_api e manifesto com hashes
  validacao.py      limites, consistência e triagem de valores suspeitos
  features.py       descanso, ciclos, eFG%, TS% e controles
  painel.py         painel jogador x partida e fluxo de exclusões
  modelagem.py      modelos mistos, ICC, R² e análises de sensibilidade
  relatorios.py     tabelas, figuras e numeros.tex
  simulacao.py      dados sintéticos com efeitos conhecidos
  pipeline.py       orquestra as etapas
testes/             testes (pytest)
referencias/        dicionário de dados do painel
notebook/           demonstração das saídas do pipeline
docs/               guia de reprodução
dados/, modelos/, relatorios/   preenchidas pelo pipeline
```
