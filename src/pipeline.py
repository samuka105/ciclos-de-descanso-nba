"""Orquestra o pipeline.

Uso:
    python -m src.pipeline tudo        # coleta, painel, modelos, relatórios
    python -m src.pipeline dados       # coleta + painel
    python -m src.pipeline analise     # modelos + relatórios
    python -m src.pipeline exemplo     # tudo com dados sintéticos
    python -m src.pipeline limpar      # apaga o que o pipeline recria
"""

import os
import shutil
import subprocess
import sys

from src import config

ETAPAS = {
    "coletar": ["src.dados"],
    "simular": ["src.simulacao"],
    "painel": ["src.painel"],
    "modelagem": ["src.modelagem"],
    "relatorios": ["src.relatorios"],
}
ALVOS = {
    "dados": ["coletar", "painel"],
    "analise": ["modelagem", "relatorios"],
    "tudo": ["coletar", "painel", "modelagem", "relatorios"],
    "exemplo": ["simular", "painel", "modelagem", "relatorios"],
}


def rodar(modulo, perfil):
    """Num processo novo, porque config lê PERFIL ao ser importado."""
    ambiente = {**os.environ, "PERFIL": perfil}
    print(f"\n=== {modulo} (perfil {perfil}) ===", flush=True)
    return subprocess.run([sys.executable, "-m", modulo], cwd=config.RAIZ, env=ambiente).returncode


def limpar():
    """Apaga o que o pipeline recria; dados/brutos e dados/interim ficam."""
    for nome in ["dados", "modelos", "relatorios"]:
        exemplo = config.RAIZ / nome / "exemplo"
        if exemplo.exists():
            shutil.rmtree(exemplo)
    for pasta in [
        config.RAIZ / "dados" / "processados",
        config.RAIZ / "modelos",
        config.RAIZ / "relatorios",
    ]:
        if pasta.exists():
            
            for item in pasta.rglob("*"):
                if item.is_file() and item.name != ".gitkeep":
                    item.unlink()
    print("Apagado o que o pipeline recria; dados/brutos e dados/interim ficaram.")


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in {*ALVOS, *ETAPAS, "limpar"}:
        print(__doc__)
        return 64  # EX_USAGE: uso incorreto
    alvo = sys.argv[1]
    if alvo == "limpar":
        limpar()
        return 0
    perfil = "exemplo" if alvo in {"exemplo", "simular"} else os.environ.get("PERFIL", "real")
    for etapa in ALVOS.get(alvo, [alvo]):
        for modulo in ETAPAS[etapa]:
            codigo = rodar(modulo, perfil)
            if codigo != 0:
                print(f"\nPipeline interrompido em {modulo} (código {codigo}).", file=sys.stderr)
                return codigo
    print("\nPipeline concluído.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
