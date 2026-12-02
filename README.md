# K-means sequencial, OpenMP e CUDA

Trabalho de computação paralela: implementação do K-means de Lloyd em C sequencial, OpenMP e CUDA. As instruções completas de compilação e execução estão em [readme.txt](readme.txt).

## Resultados medidos

Medição realizada em 2026-12-02 no WSL 2, usando a base Forest Covertype sem a coluna de rótulo: `N=581012`, `D=54`, `K=30`, `max_iter=100`. As três versões usaram `-O3` e os mesmos parâmetros. Todas chegaram ao limite de 100 iterações; não convergiram antes do limite.

| Versão | Threads | Tempo (s) | Speedup vs. sequencial |
| --- | ---: | ---: | ---: |
| Sequencial | 1 | 40.797530 | 1.00x |
| OpenMP | 1 | 40.086331 | 1.02x |
| OpenMP | 2 | 21.839960 | 1.87x |
| OpenMP | 4 | 13.639965 | 2.99x |
| OpenMP | 8 | 8.423752 | 4.84x |
| OpenMP | 16 | 8.782879 | 4.65x |
| OpenMP | 32 | 7.837906 | 5.21x |
| CUDA, incluindo cópias e `memset` | GPU | 1.177407 | 34.65x |

O tempo CUDA somente dos kernels foi **1.123834 s**, equivalente a **36.30x** sobre a versão sequencial. Para a comparação principal foi usado o tempo CUDA total, que inclui transferências host-GPU, inicializações de memória e cópia final, mas não inclui leitura do CSV nem alocação/liberação da memória GPU. O tempo das versões CPU também exclui a leitura do CSV.

O speedup é `tempo sequencial / tempo da versão`. A versão sequencial levou mais de 10 segundos, atendendo ao requisito de duração mínima. O teste rápido `bash medir.sh --teste` também passou: sequencial e OpenMP com uma thread tiveram checksum idêntico.

## Máquina e ambiente

- CPU: AMD Ryzen 5 8500G com Radeon 740M Graphics, 6 núcleos físicos e 12 threads lógicas.
- Memória: aproximadamente 15.2 GiB disponíveis ao WSL (cerca de 16 GB no ambiente informado pelo Linux).
- GPU: NVIDIA GeForce RTX 4060, 8188 MiB de memória; driver 610.88.
- Sistema: Ubuntu 24.04.3 LTS no WSL 2, kernel `6.18.58.1-microsoft-standard-WSL2`.
- Compiladores: GCC 13.3.0 e CUDA Toolkit / NVCC 12.0.
- Host reportado: `pc-laura`.

Os valores são de uma única execução de cada configuração, não médias de várias rodadas; podem variar com carga do sistema, temperatura e escalonamento. O WSL disponibilizou 12 CPUs lógicas: as configurações OpenMP de 16 e 32 threads excedem esse número e têm oversubscription. Os resultados completos e o histórico bruto estão em [readme.txt](readme.txt) e `resultados_medicao.txt`.

## Executar novamente

No WSL/Linux com a GPU acessível:

```bash
bash medir.sh covtype_54.csv 30 100
```

O script compila, mede as três versões e atualiza os tempos em `readme.txt` e nos cabeçalhos dos fontes. O log detalhado é salvo em `resultados_medicao.txt`. No Windows, as instruções estão em [readme.txt](readme.txt).
