"""Le resultados_medicao.txt e grava os tempos no topo dos fontes e no readme.txt.

Nao mede nada. Quem executa os binarios e medir.sh ou medir.ps1.
"""

import datetime
import platform
import re
import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
ARQUIVOS_C = ["kmeans_seq.c", "kmeans_omp.c", "kmeans_cuda.cu"]
README = "readme.txt"
THREADS = [1, 2, 4, 8, 16, 32]


def ler_resultados(caminho):
    texto = Path(caminho).read_text(encoding="utf-8", errors="replace")
    linhas = []
    for bruta in texto.splitlines():
        if not bruta.startswith("RESULTADO "):
            continue
        item = {}
        for parte in bruta.split()[1:]:
            if "=" not in parte:
                continue
            chave, valor = parte.split("=", 1)
            item[chave] = valor
        if "modo" in item and "tempo" in item:
            linhas.append(item)
    return linhas


def escolher(linhas):
    seq = None
    omp = {}
    cuda = None
    for item in linhas:
        modo = item["modo"]
        if modo == "seq":
            seq = item
        elif modo == "omp":
            omp[int(float(item.get("threads", "0")))] = item
        elif modo == "cuda":
            cuda = item
    return seq, omp, cuda


def ftempo(item):
    if item is None:
        return None
    return float(item["tempo"])


def fmt_s(valor):
    if valor is None:
        return "(nao medido) segundos"
    return f"{valor:.6f} segundos"


def fmt_speedup(seq, outro):
    if seq is None or outro is None or seq <= 0 or outro <= 0:
        return "-"
    return f"{seq / outro:.2f}x"


def nome_cpu():
    try:
        info = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
        for linha in info.splitlines():
            if "model name" in linha:
                return linha.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine() or "desconhecido"


def nome_gpu():
    try:
        saida = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=15,
        )
        nomes = [linha.strip() for linha in saida.splitlines() if linha.strip()]
        if nomes:
            return ", ".join(nomes)
    except (OSError, subprocess.SubprocessError):
        pass
    return "nao identificada (nvidia-smi ausente ou sem GPU)"


def bloco_tempos(seq, omp, cuda):
    base = seq or next(iter(omp.values()), None) or cuda or {}
    n = base.get("N", "?")
    d = base.get("D", "?")
    k = base.get("K", "?")
    max_iter = base.get("max_iter", "?")
    tseq = ftempo(seq)
    agora = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    linhas = [
        f"Medido em {agora} | maquina: {platform.node()}",
        f"CPU: {nome_cpu()}",
        f"GPU: {nome_gpu()}",
        f"Base: N={n} D={d} K={k} max_iter={max_iter}",
        f"versao sequencial: {fmt_s(tseq)} | speedup 1.00x",
    ]
    for nthreads in THREADS:
        item = omp.get(nthreads)
        tempo = ftempo(item)
        linhas.append(
            f"versao paralela openmp ({nthreads} thread{'s' if nthreads > 1 else ''}): "
            f"{fmt_s(tempo)} | speedup {fmt_speedup(tseq, tempo)}"
        )
    tcuda = ftempo(cuda)
    tgpu = float(cuda["tempo_gpu"]) if cuda and "tempo_gpu" in cuda else None
    tker = float(cuda["tempo_kernels"]) if cuda and "tempo_kernels" in cuda else None
    linhas.append(f"versao cuda (parede, com copias): {fmt_s(tcuda)} | speedup {fmt_speedup(tseq, tcuda)}")
    linhas.append(f"versao cuda (eventos GPU, total com copias e memset): {fmt_s(tgpu)}")
    linhas.append(f"versao cuda (apenas kernels, diagnostico): {fmt_s(tker)}")
    if tseq is not None and tseq < 10.0:
        linhas.append(
            "ATENCAO: a versao sequencial ficou abaixo de 10 segundos. "
            "Aumente max_iter (o mesmo valor nas tres versoes) e rode medir de novo."
        )
    if cuda is None:
        linhas.append("ATENCAO: CUDA nao foi medido nesta execucao. Rode de novo numa maquina com nvcc.")
    return linhas


def substituir_bloco(texto, linhas_novas, prefixo_c):
    if prefixo_c:
        miolo = "\n".join(prefixo_c + linha for linha in linhas_novas)
        novo = f"TEMPOS_MEDICAO_INICIO\n{miolo}\n{prefixo_c}TEMPOS_MEDICAO_FIM"
    else:
        miolo = "\n".join(linhas_novas)
        novo = f"TEMPOS_MEDICAO_INICIO\n{miolo}\nTEMPOS_MEDICAO_FIM"
    padrao = re.compile(r"TEMPOS_MEDICAO_INICIO.*?TEMPOS_MEDICAO_FIM", re.S)
    atualizado, qtd = padrao.subn(novo, texto, count=1)
    return atualizado, qtd


def gravar(caminho, linhas, prefixo_c):
    arquivo = RAIZ / caminho
    bruto = arquivo.read_bytes()
    quebra = "\r\n" if b"\r\n" in bruto else "\n"
    texto = bruto.decode("utf-8").replace("\r\n", "\n")
    atualizado, qtd = substituir_bloco(texto, linhas, prefixo_c)
    if qtd != 1:
        raise SystemExit(f"Bloco TEMPOS_MEDICAO nao encontrado em {caminho}")
    dados = atualizado.replace("\n", quebra).encode("utf-8")
    with open(arquivo, "wb") as saida:
        saida.write(dados)


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Uso: python scripts/registrar_tempos.py resultados_medicao.txt")
    linhas_res = ler_resultados(sys.argv[1])
    if not linhas_res:
        raise SystemExit("Nenhuma linha RESULTADO encontrada. A medicao nao rodou.")
    seq, omp, cuda = escolher(linhas_res)
    linhas = bloco_tempos(seq, omp, cuda)
    for caminho in ARQUIVOS_C:
        gravar(caminho, linhas, " * ")
    gravar(README, linhas, "")
    print("Tempos gravados em kmeans_seq.c, kmeans_omp.c, kmeans_cuda.cu e readme.txt")
    print()
    for linha in linhas:
        print(linha)


if __name__ == "__main__":
    main()
