"""Ajuste dos LMMs (eFG% e TS%) por REML.

Uso: python -m src.modelagem [--sem-sensibilidade]
"""

import argparse
import json
import sys
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.regression.mixed_linear_model import MixedLMParams
from statsmodels.tools.sm_exceptions import ConvergenceWarning

from src import config

TERMOS_DESCANSO = ["rest_1", "rest_2", "rest_3p"]
ROTULOS_TERMOS = {
    "Intercept": "Intercepto (B2B)",
    "rest_1": "1 dia vs. B2B",
    "rest_2": "2 dias vs. B2B",
    "rest_3p": "3+ dias vs. B2B",
    "is_home": "LOCAL (casa)",
    "opp_quality": "QUAL (win% adv. - 0,5)",
    "C(season_period, Treatment('inicio'))[T.meio]": "PER: meio vs. início",
    "C(season_period, Treatment('inicio'))[T.fim]": "PER: fim vs. início",
}
ESTRUTURAS = {
    # nome: (re_formula, covariâncias livres?)
    "maxima": ("~ rest_1 + rest_2 + rest_3p", True),
    "diagonal": ("~ rest_1 + rest_2 + rest_3p", False),
    "intercepto": ("~ 1", True),
}
ORDEM_RECUO = ["maxima", "diagonal", "intercepto"]
CENARIOS = {
    "principal": "estrutura máxima, todas as partidas elegíveis",
    "sem_temporadas_atipicas": "exclui 2019-20 e 2020-21",
    "sem_afastamentos_longos": f"exclui retornos após mais de "
    f"{config.LIMITE_AFASTAMENTO_LONGO} dias",
    "com_efeito_temporada": "acrescenta efeitos fixos de temporada",
    "apenas_intercepto": "estrutura parcimoniosa, só intercepto aleatório "
    "(Matuschek et al., 2017)",
}


def formula_fixa(desfecho, efeito_temporada=False):
    """Fórmula dos efeitos fixos (desfecho em p.p.)."""
    termos = [*TERMOS_DESCANSO, "is_home", "opp_quality", "C(season_period, Treatment('inicio'))"]
    if efeito_temporada:
        termos.append("C(season)")
    return f"{desfecho}_pp ~ " + " + ".join(termos)


def preparar(painel):
    """Acrescenta efg_pp e ts_pp (x 100): coeficientes em p.p."""
    return painel.assign(**{f"{d}_pp": painel[d] * 100 for d in config.DESFECHOS})


def dados_do_cenario(painel, cenario):
    if cenario == "sem_temporadas_atipicas":
        return painel[painel["temporada_atipica"] == 0]
    if cenario == "sem_afastamentos_longos":
        return painel[painel["afastamento_longo"] == 0]
    return painel


def _correlacoes(cov):
    dp = np.sqrt(np.clip(np.diag(cov), 0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        return cov / np.outer(dp, dp)


def diagnostico_singular(cov_re, escala):
    """Sinais de ajuste singular (Brown, 2021); escala = variância residual; vazia se regular."""
    problemas = []
    cov = np.asarray(cov_re, dtype=float)
    nomes = list(cov_re.columns)
    for i, nome in enumerate(nomes):
        if cov[i, i] < config.TOL_VARIANCIA_RELATIVA * escala:
            problemas.append(f"variância de {nome} praticamente nula ({cov[i, i]:.2e})")
    corr = _correlacoes(cov)
    for i in range(len(nomes)):
        for j in range(i + 1, len(nomes)):
            if np.isfinite(corr[i, j]) and abs(corr[i, j]) > config.TOL_CORRELACAO:
                problemas.append(f"correlação {nomes[i]}~{nomes[j]} = {corr[i, j]:.3f}")
    return problemas


def ajustar_robusto(modelo, free=None):
    """Tenta os otimizadores em ordem (com máscara, só os que a respeitam).

    Retorna (resultado, metodo, avisos).
    """
    avisos = set()
    metodos = config.METODOS_OTIMIZACAO if free is None else config.METODOS_COM_MASCARA
    for metodo in metodos:
        with warnings.catch_warnings(record=True) as capturados:
            warnings.simplefilter("always")
            try:
                resultado = modelo.fit(
                    reml=True, method=metodo, maxiter=config.MAX_ITERACOES, free=free
                )
            except (np.linalg.LinAlgError, ValueError) as erro:
                avisos.add(f"{metodo}: erro {erro}")
                continue
        avisos |= {
            f"{metodo}: {w.message}"
            for w in capturados
            if issubclass(w.category, (ConvergenceWarning, RuntimeWarning))
        }
        # O L-BFGS pode zerar a variância e relatar convergência com verossimilhança infinita.
        if resultado.converged and np.isfinite(resultado.llf):
            return resultado, metodo, sorted(avisos)
    return None, None, sorted(avisos)


def ajustar(painel, desfecho, estrutura, efeito_temporada=False):
    """Devolve (resultado, registro da tentativa) para uma das ESTRUTURAS.

    O resultado vem mesmo quando a tentativa é recusada por singularidade; só é None se nenhum
    otimizador convergir.
    """
    re_formula, cov_livre = ESTRUTURAS[estrutura]
    modelo = smf.mixedlm(
        formula_fixa(desfecho, efeito_temporada),
        painel,
        groups=painel["player_id"],
        re_formula=re_formula,
    )
    free = None
    if not cov_livre:
        # free é máscara (1 = estimado, 0 = fixo no valor inicial, que é zero fora da diagonal).
        free = MixedLMParams.from_components(
            fe_params=np.ones(modelo.k_fe), cov_re=np.eye(modelo.k_re)
        )
    resultado, metodo, avisos = ajustar_robusto(modelo, free=free)
    registro = {
        "estrutura": estrutura,
        "otimizador": metodo,
        "avisos": avisos,
        "convergiu": resultado is not None,
    }
    if resultado is None:
        registro.update(problemas_singularidade=[], aceito=False)
        return None, registro
    registro["problemas_singularidade"] = diagnostico_singular(resultado.cov_re, resultado.scale)
    registro["aceito"] = not registro["problemas_singularidade"]
    return resultado, registro


def selecionar_estrutura(painel, desfecho, efeito_temporada=False, inicio="maxima"):
    """Desce de `inicio` pela ORDEM_RECUO e para na primeira estrutura aceita.

    O caminho registra cada tentativa; sem estrutura aceita, o resultado é None.
    Só simplifica se o ajuste falhar
    """
    caminho = []
    for estrutura in ORDEM_RECUO[ORDEM_RECUO.index(inicio) :]:
        resultado, registro = ajustar(painel, desfecho, estrutura, efeito_temporada)
        caminho.append(registro)
        if registro["aceito"]:
            return resultado, caminho
    return None, caminho


def tabela_efeitos_fixos(resultado):
    """Efeitos fixos com erro-padrão, IC e valor-p (Wald z)."""
    termos = list(resultado.fe_params.index)
    alfa = 1 - config.NIVEL_CONFIANCA
    ic = resultado.conf_int(alpha=alfa).loc[termos]
    return pd.DataFrame(
        {
            "termo": termos,
            "rotulo": [ROTULOS_TERMOS.get(t, t) for t in termos],
            "estimativa": resultado.fe_params.to_numpy(),
            "erro_padrao": resultado.bse_fe.to_numpy(),
            "ic_inf": ic.iloc[:, 0].to_numpy(),
            "ic_sup": ic.iloc[:, 1].to_numpy(),
            "z": (resultado.fe_params / resultado.bse_fe).to_numpy(),
            "valor_p": resultado.pvalues.loc[termos].to_numpy(),
        }
    )


def r2_nakagawa(resultado):
    """R² marginal e condicional (Nakagawa et al., 2017; Johnson, 2014, para inclinações)."""
    modelo = resultado.model
    var_fixa = float(np.var(modelo.exog @ resultado.fe_params.to_numpy()))
    z = modelo.exog_re
    g = np.asarray(resultado.cov_re)
    var_aleatoria = float(np.mean(np.einsum("ij,jk,ik->i", z, g, z)))
    total = var_fixa + var_aleatoria + resultado.scale
    return {"r2_marginal": var_fixa / total, "r2_condicional": (var_fixa + var_aleatoria) / total}


def calcular_icc(painel, desfecho):
    """ICC nulo e ajustado, só com intercepto aleatório 

    Com inclinações, a fração de variância entre jogadores deixa de ser única.
    """
    por_modelo = {}
    for nome, formula in [("nulo", f"{desfecho}_pp ~ 1"), ("ajustado", formula_fixa(desfecho))]:
        resultado, metodo, _ = ajustar_robusto(
            smf.mixedlm(formula, painel, groups=painel["player_id"])
        )
        if resultado is None:
            por_modelo[nome] = {"convergiu": False}
            continue
        var_u = float(np.asarray(resultado.cov_re)[0, 0])
        por_modelo[nome] = {
            "var_entre_jogadores": var_u,
            "var_residual": float(resultado.scale),
            "icc": var_u / (var_u + resultado.scale),
            "convergiu": True,
            "otimizador": metodo,
        }
    return por_modelo


def teste_inclinacoes(painel, desfecho, resultado, estrutura):
    """LRT por REML das inclinações aleatórias contra o modelo só com intercepto.

    O p é conservador: as variâncias testadas estão na fronteira, em zero.
    """
    if estrutura == "intercepto":
        return {"aplicavel": False, "motivo": "estrutura final sem inclinações aleatórias"}
    nulo, _ = ajustar(painel, desfecho, "intercepto")
    if nulo is None:
        return {"aplicavel": False, "motivo": "modelo de intercepto não convergiu"}
    k = resultado.model.k_re
    parametros_extras = (k * (k + 1) // 2 - 1) if ESTRUTURAS[estrutura][1] else (k - 1)
    estatistica = 2 * (resultado.llf - nulo.llf)
    return {
        "aplicavel": True,
        "estatistica": float(estatistica),
        "graus_liberdade": int(parametros_extras),
        "valor_p_conservador": float(stats.chi2.sf(max(estatistica, 0), parametros_extras)),
    }


def efeitos_individuais(resultado):
    """Efeito de cada ciclo por jogador: efeito fixo + previsão do aleatório (b_k + v_ik)."""
    linhas = []
    for jogador, aleatorios in resultado.random_effects.items():
        linha = {"player_id": int(jogador), "intercepto_aleatorio": float(aleatorios.iloc[0])}
        for termo in TERMOS_DESCANSO:
            desvio = float(aleatorios[termo]) if termo in aleatorios.index else 0.0
            linha[f"efeito_{termo}"] = float(resultado.fe_params[termo]) + desvio
        linhas.append(linha)
    return pd.DataFrame(linhas)


def resumo_ajuste(resultado, caminho, painel):
    """Bloco de resultados.json para um ajuste aceito."""
    cov = resultado.cov_re
    return {
        "estrutura_final": caminho[-1]["estrutura"],
        "caminho_estrutura": caminho,
        "observacoes": int(resultado.nobs),
        "jogadores": int(painel["player_id"].nunique()),
        "log_verossimilhanca_reml": float(resultado.llf),
        "variancia_residual": float(resultado.scale),
        "cov_efeitos_aleatorios": cov.to_dict(),
        "correlacoes_efeitos_aleatorios": pd.DataFrame(
            _correlacoes(cov.to_numpy()), index=cov.index, columns=cov.columns
        ).to_dict(),
        "efeitos_fixos": tabela_efeitos_fixos(resultado).to_dict(orient="records"),
        **r2_nakagawa(resultado),
    }


def analisar(painel, sensibilidade=True):
    """Todos os ajustes: o conteúdo de resultados.json e, à parte, o que vai para modelos/."""
    resultados = {
        "estimacao": "REML; testes de Wald (z) para os efeitos fixos",
        "escala": "desfechos em pontos percentuais (proporção x 100)",
        "cenarios": CENARIOS,
        "desfechos": {},
    }
    artefatos = {}
    painel = preparar(painel)
    for desfecho in config.DESFECHOS:
        print(f"[{desfecho}] cenário principal")
        resultado, caminho = selecionar_estrutura(painel, desfecho)
        for tentativa in caminho:
            print(
                f"    estrutura {tentativa['estrutura']}: "
                f"{'aceita' if tentativa['aceito'] else 'rejeitada'} "
                f"{tentativa.get('problemas_singularidade') or ''}"
            )
        if resultado is None:
            raise RuntimeError(f"nenhuma estrutura aleatória aceitável para {desfecho}")
        bloco = {"principal": resumo_ajuste(resultado, caminho, painel)}
        estrutura = bloco["principal"]["estrutura_final"]
        bloco["icc"] = calcular_icc(painel, desfecho)
        bloco["teste_inclinacoes"] = teste_inclinacoes(painel, desfecho, resultado, estrutura)
        artefatos[desfecho] = {
            "residuos": pd.DataFrame(
                {"ajustado": resultado.fittedvalues, "residuo": resultado.resid}
            ),
            "individuais": efeitos_individuais(resultado),
            "resumo": str(resultado.summary()),
        }
        if sensibilidade:
            bloco["sensibilidade"] = {}
            for cenario in CENARIOS:
                if cenario == "principal":
                    continue
                print(f"[{desfecho}] sensibilidade: {cenario}")
                amostra = dados_do_cenario(painel, cenario)
                resultado_cenario, caminho_cenario = selecionar_estrutura(
                    amostra,
                    desfecho,
                    efeito_temporada=(cenario == "com_efeito_temporada"),
                    inicio="intercepto" if cenario == "apenas_intercepto" else estrutura,
                )
                bloco["sensibilidade"][cenario] = (
                    resumo_ajuste(resultado_cenario, caminho_cenario, amostra)
                    if resultado_cenario is not None
                    else {
                        "erro": "nenhuma estrutura aceitável",
                        "caminho_estrutura": caminho_cenario,
                    }
                )
        resultados["desfechos"][desfecho] = bloco
    return resultados, artefatos


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--sem-sensibilidade", action="store_true", help="ajusta apenas o cenário principal"
    )
    args = parser.parse_args()
    painel = pd.read_parquet(config.PAINEL)
    try:
        resultados, artefatos = analisar(painel, sensibilidade=not args.sem_sensibilidade)
    except RuntimeError as erro:
        print(f"ERRO: {erro}", file=sys.stderr)
        return 3
    config.RELATORIOS.mkdir(parents=True, exist_ok=True)
    config.MODELOS.mkdir(parents=True, exist_ok=True)
    config.RESULTADOS.write_text(
        json.dumps(resultados, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    for desfecho, artefato in artefatos.items():
        artefato["residuos"].to_parquet(config.MODELOS / f"residuos_{desfecho}.parquet")
        artefato["individuais"].to_csv(
            config.MODELOS / f"efeitos_individuais_{desfecho}.csv", index=False
        )
        (config.MODELOS / f"resumo_{desfecho}.txt").write_text(
            artefato["resumo"], encoding="utf-8"
        )
    print(f"Resultados gravados em {config.RESULTADOS.relative_to(config.RAIZ)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
