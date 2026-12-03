"""Gera um CSV sintetico para o teste rapido (scripts/medir.sh --teste / scripts/medir.ps1 -Teste)."""

import random
import sys

rng = random.Random(1)
n = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
d = int(sys.argv[2]) if len(sys.argv) > 2 else 6
grupos = int(sys.argv[3]) if len(sys.argv) > 3 else 4
caminho = sys.argv[4] if len(sys.argv) > 4 else "teste_rapido.csv"

with open(caminho, "w", encoding="utf-8") as saida:
    for i in range(n):
        centro = (i % grupos) * 8.0
        saida.write(",".join(f"{centro + rng.uniform(-1.5, 1.5):.4f}" for _ in range(d)) + "\n")
