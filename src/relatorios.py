"""Gera tabelas (LaTeX/CSV), figuras e numeros.tex, cujas macros evitam copiar números à mão."""

import json
import sys

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from scipy import stats

from src import config
from src.modelagem import ROTULOS_TERMOS, TERMOS_DESCANSO

matplotlib.use("Agg")  


COR = {"efg": "#2a78d6", "ts": "#eb6834"}
MARCADOR = {"efg": "o", "ts": "s"}
TINTA = "#0b0b0b"
TINTA_SECUNDARIA = "#52514e"
GRADE = "#e4e3df"
ROTULO_DESCANSO = {"B2B": "B2B", "1": "1 dia", "2": "2 dias", "3+": "3+ dias"}


def num(valor, casas=2):
    """Vírgula decimal e o menos do LaTeX; o que arredonda para zero sai sem sinal (0,00)."""
    texto = f"{abs(valor):.{casas}f}".replace(".", ",")
    return f"$-${texto}" if round(valor, casas) < 0 else texto


def inteiro(valor):
    """71517 -> '71.517'."""
    return f"{int(valor):,}".replace(",", ".")


def valor_p(p):
    return "$<$ 0,001" if p < 0.001 else num(p, 3)


def intervalo(inf, sup):
    return f"[{num(inf)}; {num(sup)}]"


def ou_na(valor, formatar=num):
    return "n/a" if np.isnan(valor) else formatar(valor)


def tabela_latex(cabecalho, linhas, legenda, rotulo, alinhamento):
    corpo = "\n".join("      " + " & ".join(linha) + r" \\" for linha in linhas)
    return (
        "% Gerado por src/relatorios.py. Não edite à mão: rode o pipeline.\n"
        "\\begin{table}[ht]\n"
        "   \\centering\n"
        f"   \\caption{{{legenda}}}\n"
        f"   \\label{{{rotulo}}}\n"
        f"   \\begin{{tabular}}{{{alinhamento}}}\n"
        "      \\toprule\n"
        f"      {' & '.join(cabecalho)} \\\\\n"
        "      \\midrule\n"
        f"{corpo}\n"
        "      \\bottomrule\n"
        "   \\end{tabular}\n"
        "\\end{table}\n"
    )


def gravar_tabela(nome, tabela, latex):
    tabela.to_csv(config.TABELAS / f"{nome}.csv", index=False)
    (config.TABELAS / f"{nome}.tex").write_text(latex, encoding="utf-8")


def _por_termo(ajuste):
    return {efeito["termo"]: efeito for efeito in ajuste["efeitos_fixos"]}


def tabela_fluxo(relatorio):
    linhas = [
        [
            etapa["etapa"].replace("%", r"\%").replace(">=", r"$\geq$"),
            inteiro(etapa["observacoes"]),
            inteiro(etapa["jogadores"]),
            inteiro(etapa["jogador_temporadas"]),
        ]
        for etapa in relatorio["etapas"]
    ]
    latex = tabela_latex(
        ["Etapa", "Partidas", "Jogadores", "Jogador-temporadas"],
        linhas,
        "Construção da amostra analítica",
        "tab:fluxo-amostra",
        "@{}p{7.5cm}rrr@{}",
    )
    gravar_tabela("fluxo_amostra", pd.DataFrame(relatorio["etapas"]), latex)


def tabela_descritivas(painel):
    """Média e desvio-padrão por ciclo, em %."""
    grupos = painel.groupby("rest_cat", observed=True)
    descritivas = pd.DataFrame(
        {
            "ciclo": [str(c) for c in grupos.size().index],
            "n_obs": grupos.size().to_numpy(),
            "efg_media": grupos["efg"].mean().to_numpy() * 100,
            "efg_dp": grupos["efg"].std().to_numpy() * 100,
            "ts_media": grupos["ts"].mean().to_numpy() * 100,
            "ts_dp": grupos["ts"].std().to_numpy() * 100,
        }
    )
    linhas = [
        [
            ROTULO_DESCANSO[r.ciclo],
            inteiro(r.n_obs),
            f"{num(r.efg_media, 1)} $\\pm$ {num(r.efg_dp, 1)}",
            f"{num(r.ts_media, 1)} $\\pm$ {num(r.ts_dp, 1)}",
        ]
        for r in descritivas.itertuples()
    ]
    latex = tabela_latex(
        ["Ciclo de descanso", "$n$ (obs.)", r"eFG\% (média $\pm$ dp)", r"TS\% (média $\pm$ dp)"],
        linhas,
        "Estatísticas descritivas por ciclo de descanso",
        "tab:descritivas",
        "@{}lrcc@{}",
    )
    gravar_tabela("descritivas", descritivas, latex)


def tabela_efeitos(resultados, desfecho):
    """Efeitos fixos do modelo principal (p.p.), na ordem de ROTULOS_TERMOS."""
    efeitos = pd.DataFrame(resultados["desfechos"][desfecho]["principal"]["efeitos_fixos"])
    posicao = {termo: i for i, termo in enumerate(ROTULOS_TERMOS)}
    efeitos = efeitos.sort_values("termo", key=lambda termos: termos.map(posicao))
    linhas = [
        [
            r.rotulo.replace("%", r"\%"),
            num(r.estimativa),
            intervalo(r.ic_inf, r.ic_sup),
            "n/a" if r.termo == "Intercept" else valor_p(r.valor_p),
        ]
        for r in efeitos.itertuples()
    ]
    nome = config.DESFECHOS[desfecho].replace("%", r"\%")
    latex = tabela_latex(
        ["Termo", "Estimativa (p.p.)", r"IC 95\%", "valor-$p$"],
        linhas,
        f"Efeitos fixos do LMM para a {nome}",
        f"tab:lmm-{desfecho}",
        "@{}lccc@{}",
    )
    gravar_tabela(f"efeitos_fixos_{desfecho}", efeitos, latex)


def tabela_variancias(resultados):
    """Desvios-padrão dos efeitos aleatórios (p.p.), ICC, R² e LRT por desfecho."""
    linhas, registros = [], []
    for desfecho, rotulo in config.DESFECHOS.items():
        bloco = resultados["desfechos"][desfecho]
        principal = bloco["principal"]
        cov = pd.DataFrame(principal["cov_efeitos_aleatorios"])
        dp = {k: float(np.sqrt(cov.loc[k, k])) for k in cov.columns}
        teste = bloco["teste_inclinacoes"]
        registro = {
            "desfecho": desfecho,
            "estrutura": principal["estrutura_final"],
            "dp_intercepto": dp.get("Group", np.nan),  # o statsmodels chama o intercepto de Group
            "dp_rest_1": dp.get("rest_1", np.nan),
            "dp_rest_2": dp.get("rest_2", np.nan),
            "dp_rest_3p": dp.get("rest_3p", np.nan),
            "dp_residual": float(np.sqrt(principal["variancia_residual"])),
            "icc_nulo": bloco["icc"]["nulo"].get("icc", np.nan),
            "r2_marginal": principal["r2_marginal"],
            "r2_condicional": principal["r2_condicional"],
            "lrt": teste.get("estatistica", np.nan),
            "lrt_gl": teste.get("graus_liberdade"),
            "lrt_p": teste.get("valor_p_conservador", np.nan),
        }
        registros.append(registro)
        linhas.append(
            [
                rotulo.replace("%", r"\%"),
                ou_na(registro["dp_intercepto"]),
                ou_na(registro["dp_rest_1"]),
                ou_na(registro["dp_rest_2"]),
                ou_na(registro["dp_rest_3p"]),
                num(registro["dp_residual"]),
                num(registro["icc_nulo"], 3),
                ou_na(registro["lrt_p"], valor_p),
            ]
        )
    latex = tabela_latex(
        [
            "Desfecho",
            "$\\sigma_{u_0}$",
            "$\\sigma_{v_1}$",
            "$\\sigma_{v_2}$",
            "$\\sigma_{v_3}$",
            "$\\sigma_{\\varepsilon}$",
            "ICC",
            "valor-$p$ (LRT)",
        ],
        linhas,
        "Componentes de variância (desvios-padrão em p.p.), ICC do modelo nulo e "
        "teste das inclinações aleatórias",
        "tab:variancias",
        "@{}lccccccc@{}",
    )
    variancias = pd.DataFrame(registros)
    gravar_tabela("variancias", variancias, latex)
    return variancias


def tabela_sensibilidade(resultados):
    """Efeitos do descanso (p.p.) no modelo principal e em cada cenário de sensibilidade."""
    registros = []
    for desfecho in config.DESFECHOS:
        bloco = resultados["desfechos"][desfecho]
        cenarios = {"principal": bloco["principal"], **bloco.get("sensibilidade", {})}
        for cenario, ajuste in cenarios.items():
            if "efeitos_fixos" not in ajuste:  # cenário sem estrutura aceitável
                continue
            efeitos = _por_termo(ajuste)
            registros.append(
                {
                    "desfecho": desfecho,
                    "cenario": cenario,
                    "observacoes": ajuste["observacoes"],
                    "estrutura": ajuste["estrutura_final"],
                    **{t: efeitos[t]["estimativa"] for t in TERMOS_DESCANSO},
                    **{
                        f"{t}_ic": intervalo(efeitos[t]["ic_inf"], efeitos[t]["ic_sup"])
                        for t in TERMOS_DESCANSO
                    },
                }
            )
    sensibilidade = pd.DataFrame(registros)
    linhas = [
        [
            config.DESFECHOS[r.desfecho].replace("%", r"\%"),
            r.cenario.replace("_", " "),
            inteiro(r.observacoes),
            num(r.rest_1),
            num(r.rest_2),
            num(r.rest_3p),
        ]
        for r in sensibilidade.itertuples()
    ]
    latex = tabela_latex(
        ["Desfecho", "Cenário", "$n$", "1 dia", "2 dias", "3+ dias"],
        linhas,
        "Efeitos do descanso vs.\\ B2B (p.p.) nas análises de sensibilidade",
        "tab:sensibilidade",
        "@{}llrccc@{}",
    )
    gravar_tabela("sensibilidade", sensibilidade, latex)


def macros_numeros(painel, relatorio, resultados, variancias):
    """Grava numeros.tex, com uma macro LaTeX por número citado no texto."""
    comparacao = relatorio["descanso_jogador_vs_equipe"]
    macros = {
        "nObservacoes": inteiro(len(painel)),
        "nJogadores": inteiro(painel["player_id"].nunique()),
        "nJogadorTemporadas": inteiro(painel[["player_id", "season"]].drop_duplicates().shape[0]),
        "nCategoriaDiferenteEquipe": inteiro(comparacao["categoria_diferente"]),
        "pctCategoriaDiferenteEquipe": num(
            100 * comparacao["categoria_diferente"] / comparacao["partidas_comparaveis"], 1
        ),
    }
    for desfecho in config.DESFECHOS:
        # Nomes de macro LaTeX só aceitam letras: efg -> Efg, rest_1 -> Um.
        sufixo = desfecho.capitalize()
        efeitos = _por_termo(resultados["desfechos"][desfecho]["principal"])
        for termo, nome in [("rest_1", "Um"), ("rest_2", "Dois"), ("rest_3p", "Tres")]:
            efeito = efeitos[termo]
            macros[f"beta{nome}{sufixo}"] = num(efeito["estimativa"])
            macros[f"beta{nome}{sufixo}IC"] = intervalo(efeito["ic_inf"], efeito["ic_sup"])
        linha = variancias[variancias["desfecho"] == desfecho].iloc[0]
        macros[f"icc{sufixo}"] = num(linha["icc_nulo"], 3)
        macros[f"rMarginal{sufixo}"] = num(linha["r2_marginal"], 3)
        macros[f"rCondicional{sufixo}"] = num(linha["r2_condicional"], 3)
    texto = "% Gerado por src/relatorios.py. Use \\input{numeros} e cite as macros no texto.\n"
    texto += "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()) + "\n"
    (config.TABELAS / "numeros.tex").write_text(texto, encoding="utf-8")


def _virgula(valor, _posicao):
    texto = f"{valor:g}".replace(".", ",")
    return texto.replace("-", "\u2212")


def _estilo(ax, numericos="xy"):
    """Estilo comum dos eixos; numericos indica os eixos com vírgula decimal."""
    if "x" in numericos:
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(_virgula))
    if "y" in numericos:
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(_virgula))
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(TINTA_SECUNDARIA)
    ax.tick_params(colors=TINTA_SECUNDARIA, labelsize=9)
    ax.grid(axis="y", color=GRADE, linewidth=0.8)
    ax.set_axisbelow(True)


def figura_descritiva(painel):
    """Média por ciclo (IC 95%)."""
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    x = np.arange(len(config.CATEGORIAS_DESCANSO))
    for k, (desfecho, rotulo) in enumerate(config.DESFECHOS.items()):
        por_ciclo = painel.groupby("rest_cat", observed=True)[desfecho]
        media = por_ciclo.mean().to_numpy() * 100
        erro = 1.96 * por_ciclo.std().to_numpy() / np.sqrt(por_ciclo.size().to_numpy()) * 100
        deslocamento = -0.08 if k == 0 else 0.08
        ax.errorbar(
            x + deslocamento,
            media,
            yerr=erro,
            fmt=MARCADOR[desfecho] + "-",
            color=COR[desfecho],
            markersize=6,
            linewidth=2,
            capsize=3,
            label=rotulo,
        )
        ax.annotate(
            rotulo,
            (x[-1] + deslocamento, media[-1]),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=TINTA,
        )
    ax.set_xticks(x, [ROTULO_DESCANSO[c] for c in config.CATEGORIAS_DESCANSO])
    ax.set_xlim(-0.4, len(x) - 0.3)
    ax.set_ylabel("Eficiência média (%)", color=TINTA, fontsize=10)
    ax.set_xlabel("Ciclo de descanso", color=TINTA, fontsize=10)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    _estilo(ax, numericos="y")
    fig.tight_layout()
    fig.savefig(config.FIGURAS / "descritiva_por_ciclo.png", dpi=300, facecolor="white")
    plt.close(fig)


def figura_efeitos(resultados):
    """Efeitos do descanso vs. B2B (IC 95%)."""
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    y = np.arange(len(TERMOS_DESCANSO))[::-1]
    for k, (desfecho, rotulo) in enumerate(config.DESFECHOS.items()):
        efeitos = _por_termo(resultados["desfechos"][desfecho]["principal"])
        est = np.array([efeitos[t]["estimativa"] for t in TERMOS_DESCANSO])
        inf = np.array([efeitos[t]["ic_inf"] for t in TERMOS_DESCANSO])
        sup = np.array([efeitos[t]["ic_sup"] for t in TERMOS_DESCANSO])
        deslocamento = 0.12 if k == 0 else -0.12
        ax.errorbar(
            est,
            y + deslocamento,
            xerr=[est - inf, sup - est],
            fmt=MARCADOR[desfecho],
            color=COR[desfecho],
            markersize=6,
            linewidth=2,
            capsize=3,
            label=rotulo,
        )
    ax.axvline(0, color=TINTA_SECUNDARIA, linewidth=1)
    ax.set_yticks(y, ["1 dia", "2 dias", "3+ dias"])
    ax.set_xlabel("Diferença em relação ao B2B (p.p.)", color=TINTA, fontsize=10)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    _estilo(ax, numericos="x")
    ax.grid(axis="x", color=GRADE, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(config.FIGURAS / "efeitos_fixos_descanso.png", dpi=300, facecolor="white")
    plt.close(fig)


def figura_heterogeneidade(desfecho):
    """Histograma dos efeitos individuais."""
    individuais = pd.read_csv(config.MODELOS / f"efeitos_individuais_{desfecho}.csv")
    termos = [
        ("efeito_rest_1", "1 dia"),
        ("efeito_rest_2", "2 dias"),
        ("efeito_rest_3p", "3+ dias"),
    ]
    fig, eixos = plt.subplots(1, 3, figsize=(7.2, 2.8), sharey=True)
    for ax, (coluna, titulo) in zip(eixos, termos, strict=True):
        valores = individuais[coluna]
        ax.hist(valores, bins=30, color=COR[desfecho], edgecolor="white", linewidth=0.5)
        ax.axvline(0, color=TINTA_SECUNDARIA, linewidth=1)
        ax.axvline(valores.mean(), color=TINTA, linewidth=1, linestyle="--")
        ax.set_title(f"{titulo} vs. B2B", fontsize=9, color=TINTA)
        ax.set_xlabel("Efeito individual (p.p.)", fontsize=8, color=TINTA)
        _estilo(ax)
    eixos[0].set_ylabel("Jogadores", fontsize=9, color=TINTA)
    fig.tight_layout()
    fig.savefig(config.FIGURAS / f"heterogeneidade_{desfecho}.png", dpi=300, facecolor="white")
    plt.close(fig)


def _pontos_qq(valores, maximo=5000):
    """Pontos (teórico, amostral) do Q-Q normal, no máximo `maximo`, igualmente espaçados.

    O quantil teórico usa a posição na amostra inteir.Com a da amostra reduzida, os extremos
    pareceriam mais perto do centro.
    """
    amostra = np.sort(np.asarray(valores, dtype=float))
    posicoes = np.arange(len(amostra))
    if len(amostra) > maximo:
        posicoes = np.linspace(0, len(amostra) - 1, maximo).astype(int)
    return stats.norm.ppf((posicoes + 0.5) / len(amostra)), amostra[posicoes]


def figura_diagnostico(desfecho):
    """Resíduos x ajustados e Q-Q dos resíduos e dos interceptos aleatórios."""
    residuos = pd.read_parquet(config.MODELOS / f"residuos_{desfecho}.parquet")
    individuais = pd.read_csv(config.MODELOS / f"efeitos_individuais_{desfecho}.csv")
    fig, eixos = plt.subplots(1, 3, figsize=(7.2, 2.6))
    eixos[0].hexbin(
        residuos["ajustado"],
        residuos["residuo"],
        gridsize=40,
        cmap="Blues",
        mincnt=1,
        linewidths=0,
    )
    eixos[0].axhline(0, color=TINTA_SECUNDARIA, linewidth=1)
    eixos[0].set_xlabel("Valor ajustado (p.p.)", fontsize=8)
    eixos[0].set_ylabel("Resíduo (p.p.)", fontsize=8)
    for ax, valores, titulo in [
        (eixos[1], residuos["residuo"], "Q-Q dos resíduos"),
        (eixos[2], individuais["intercepto_aleatorio"], "Q-Q dos interceptos"),
    ]:
        teorico, amostra = _pontos_qq(valores.to_numpy())
        ax.plot(teorico, amostra, "o", color=COR[desfecho], markersize=2)
        inclinacao, intercepto = np.polyfit(teorico, amostra, 1)
        ax.plot(teorico, intercepto + inclinacao * teorico, color=TINTA_SECUNDARIA, linewidth=1)
        ax.set_title(titulo, fontsize=9)
        ax.set_xlabel("Quantil teórico", fontsize=8)
    for ax in eixos:
        _estilo(ax)
    fig.tight_layout()
    fig.savefig(config.FIGURAS / f"diagnostico_{desfecho}.png", dpi=300, facecolor="white")
    plt.close(fig)


def gerar():
    """Lê painel, relatório e resultados e grava todas as tabelas, macros e figuras."""
    config.TABELAS.mkdir(parents=True, exist_ok=True)
    config.FIGURAS.mkdir(parents=True, exist_ok=True)
    painel = pd.read_parquet(config.PAINEL)
    relatorio = json.loads(config.RELATORIO_CONSTRUCAO.read_text(encoding="utf-8"))
    resultados = json.loads(config.RESULTADOS.read_text(encoding="utf-8"))

    tabela_fluxo(relatorio)
    tabela_descritivas(painel)
    for desfecho in config.DESFECHOS:
        tabela_efeitos(resultados, desfecho)
        figura_heterogeneidade(desfecho)
        figura_diagnostico(desfecho)
    variancias = tabela_variancias(resultados)
    tabela_sensibilidade(resultados)
    macros_numeros(painel, relatorio, resultados, variancias)
    figura_descritiva(painel)
    figura_efeitos(resultados)


def main():
    gerar()
    print(
        f"Tabelas em {config.TABELAS.relative_to(config.RAIZ)}; "
        f"figuras em {config.FIGURAS.relative_to(config.RAIZ)}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
