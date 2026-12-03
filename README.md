# K-means sequencial, OpenMP e CUDA

Trabalho de computação paralela: implementação do K-means de Lloyd em C sequencial, OpenMP e CUDA. As instruções completas de compilação e execução estão em [readme.txt](readme.txt).

## Estrutura

- `kmeans_seq.c`, `kmeans_omp.c`, `kmeans_cuda.cu`: implementações do algoritmo.
- `Makefile`: compilação das três versões.
- `scripts/`: scripts de medição, geração de entrada pequena e registro dos resultados.
- `README.md`, `readme.txt`, `enunciado.txt`: apresentação, instruções exigidas e enunciado.

## Resultados medidos

Medição realizada em 2026-12-02 às 21:11 no WSL 2, usando a base Forest Covertype sem a coluna de rótulo: `N=581012`, `D=54`, `K=30`, `max_iter=100`. As três versões usaram `-O3` e os mesmos parâmetros. Todas chegaram ao limite de 100 iterações; não convergiram antes do limite.

| Versão | Threads | Tempo (s) | Speedup vs. sequencial |
| --- | ---: | ---: | ---: |
| Sequencial | 1 | 39.308621 | 1.00x |
| OpenMP | 1 | 35.804994 | 1.10x |
| OpenMP | 2 | 19.842305 | 1.98x |
| OpenMP | 4 | 12.817576 | 3.07x |
| OpenMP | 8 | 8.345771 | 4.71x |
| OpenMP | 16 | 8.662783 | 4.54x |
| OpenMP | 32 | 7.552647 | 5.20x |
| CUDA, tempo de parede | GPU | 1.174308 | 33.47x |

O tempo de parede CUDA inclui cópia inicial para a GPU, iterações/sincronizações e cópia dos resultados de volta; exclui leitura do CSV, alocações e liberações de memória. O tempo CUDA medido por eventos para o intervalo total foi **1.172198 s**, e o acumulado dos kernels foi **1.115768 s**. Esses valores de evento são métricas de dispositivo; não são usados para calcular speedup. O speedup CUDA de **33.47x** usa o tempo de parede. A CPU também usa tempo de parede no laço do algoritmo e exclui leitura, inicialização e alocações; a transferência H2D/DtoH é custo próprio da execução na GPU e está incluída para refletir o tempo prático dessa versão.

O speedup é `tempo sequencial / tempo da versão`. A versão sequencial levou mais de 10 segundos, atendendo ao requisito de duração mínima. O teste rápido `bash scripts/medir.sh --teste` também passou: sequencial e OpenMP com uma thread tiveram checksum idêntico.

## Máquina e ambiente

- CPU: AMD Ryzen 5 8500G com Radeon 740M Graphics, 6 núcleos físicos e 12 threads lógicas.
- Memória: aproximadamente 15.2 GiB disponíveis ao WSL (cerca de 16 GB no ambiente informado pelo Linux).
- GPU: NVIDIA GeForce RTX 4060, 8188 MiB de memória; driver 610.88.
- Sistema: Ubuntu 24.04.3 LTS no WSL 2, kernel `6.18.58.1-microsoft-standard-WSL2`.
- Compiladores: GCC 13.3.0 e CUDA Toolkit / NVCC 12.0.
- Host reportado: `pc-laura`.

Os valores são de uma única execução de cada configuração, não médias de várias rodadas; podem variar com carga do sistema, temperatura e escalonamento. O WSL disponibilizou 12 CPUs lógicas: as configurações OpenMP de 16 e 32 threads excedem esse número e têm oversubscription. Os resultados completos estão em [readme.txt](readme.txt); o log bruto `resultados_medicao.txt` é gerado localmente e não é versionado.

## Executar novamente

No WSL/Linux com a GPU acessível:

```bash
bash scripts/medir.sh covtype_54.csv 30 100
```

O script compila e executa as versões, salvando o log em `resultados_medicao.txt` e atualizando os tempos no `readme.txt` e nos cabeçalhos dos fontes. No Windows, execute `scripts/medir.ps1`; as instruções estão em [readme.txt](readme.txt).
