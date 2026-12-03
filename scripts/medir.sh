#!/usr/bin/env bash
# Mede sequencial, OpenMP (1, 2, 4, 8, 16, 32) e CUDA na maquina atual
# e grava os tempos no topo dos fontes e no readme.txt.
#
# Uso:
#   bash scripts/medir.sh
#   bash scripts/medir.sh covtype_54.csv 30 100
#   bash scripts/medir.sh --teste
set -euo pipefail
cd "$(dirname "$0")/.."

MODO="medir"
if [[ "${1:-}" == "--teste" ]]; then
  MODO="teste"
  shift
fi

CSV="${1:-covtype_54.csv}"
K="${2:-30}"
MAX_ITER="${3:-100}"
LOG="resultados_medicao.txt"

achar_python() {
  if command -v python3 >/dev/null 2>&1; then
    echo python3
  elif command -v python >/dev/null 2>&1; then
    echo python
  else
    echo ""
  fi
}

compilar() {
  echo "== Compilando =="
  gcc -O3 -std=c11 kmeans_seq.c -o kmeans_seq -lm
  gcc -O3 -std=c11 -fopenmp kmeans_omp.c -o kmeans_omp -lm
  if command -v nvcc >/dev/null 2>&1; then
    nvcc -O3 kmeans_cuda.cu -o kmeans_cuda
  else
    echo "nvcc nao encontrado. A versao CUDA fica de fora desta medicao."
  fi
}

baixar_covertype() {
  if [[ -f "$CSV" ]]; then
    return
  fi
  if [[ "$CSV" != "covtype_54.csv" ]]; then
    echo "Arquivo nao encontrado: $CSV"
    exit 1
  fi
  echo "== Baixando Forest Covertype (UCI) =="
  if [[ ! -f covtype.data ]]; then
    URL="https://archive.ics.uci.edu/ml/machine-learning-databases/covtype/covtype.data.gz"
    if command -v wget >/dev/null 2>&1; then
      wget -O covtype.data.gz "$URL"
    else
      curl -L -o covtype.data.gz "$URL"
    fi
    gunzip -f covtype.data.gz
  fi
  cut -d',' -f1-54 covtype.data > covtype_54.csv
  echo "Gerado covtype_54.csv (54 atributos, sem a coluna de classe)."
}

gerar_teste() {
  local py
  py="$(achar_python)"
  if [[ -z "$py" ]]; then
    echo "Python nao encontrado. Instale python3 para o teste rapido."
    exit 1
  fi
  "$py" scripts/gerar_teste.py
}

checksum_de() {
  grep -o 'checksum=[0-9]*' "$1" | head -n 1 | cut -d= -f2
}

if [[ "$MODO" == "teste" ]]; then
  gerar_teste
  compilar
  echo "== Sequencial =="
  ./kmeans_seq teste_rapido.csv 4 20 | tee seq_teste.txt
  echo "== OpenMP 1 thread =="
  OMP_NUM_THREADS=1 OMP_PROC_BIND=close ./kmeans_omp teste_rapido.csv 4 20 | tee omp_teste.txt
  CS_SEQ="$(checksum_de seq_teste.txt)"
  CS_OMP="$(checksum_de omp_teste.txt)"
  echo "checksum seq=$CS_SEQ omp1=$CS_OMP"
  rm -f seq_teste.txt omp_teste.txt
  if [[ "$CS_SEQ" != "$CS_OMP" ]]; then
    echo "FALHOU: com 1 thread o checksum deveria bater com o sequencial."
    exit 1
  fi
  echo "OK: sequencial e OpenMP com 1 thread produziram as mesmas atribuicoes."
  exit 0
fi

baixar_covertype
compilar

export OMP_PROC_BIND="${OMP_PROC_BIND:-close}"
: > "$LOG"
{
  echo "# medicao $(date -Iseconds 2>/dev/null || date)"
  echo "# csv=$CSV K=$K max_iter=$MAX_ITER"
  echo
  echo "## sequencial"
  ./kmeans_seq "$CSV" "$K" "$MAX_ITER"
  echo
  for T in 1 2 4 8 16 32; do
    echo "## openmp $T"
    OMP_NUM_THREADS="$T" ./kmeans_omp "$CSV" "$K" "$MAX_ITER"
    echo
  done
  if [[ -x ./kmeans_cuda ]]; then
    echo "## cuda"
    ./kmeans_cuda "$CSV" "$K" "$MAX_ITER"
    echo
  fi
} 2>&1 | tee "$LOG"

echo
echo "Log salvo em $LOG"
PY="$(achar_python)"
if [[ -n "$PY" ]]; then
  "$PY" scripts/registrar_tempos.py "$LOG"
else
  echo "Python nao encontrado. Copie as linhas RESULTADO de $LOG para o readme e para o topo dos fontes."
fi

if grep -q "Tempo sequencial:" "$LOG"; then
  TSEQ="$(grep "Tempo sequencial:" "$LOG" | tail -n 1 | awk '{print $3}')"
  awk -v t="$TSEQ" 'BEGIN { if (t+0 < 10.0) exit 1 }' || {
    echo
    echo "AVISO: tempo sequencial = ${TSEQ}s, abaixo dos 10s pedidos no enunciado."
    echo "Rode de novo com mais iteracoes, por exemplo:"
    echo "  bash scripts/medir.sh $CSV $K 300"
  }
fi
