========================================================================
TRABALHO DE COMPUTACAO PARALELA - ALGORITMO K-MEANS (SEQUENCIAL, OPENMP E CUDA)
========================================================================

1. EXPLICACAO SOBRE A APLICACAO
------------------------------------------------------------------------
O algoritmo K-means (algoritmo de Lloyd) e um metodo nao supervisionado de
agrupamento (clustering) que particiona N pontos de dimensao D em K grupos
(clusters), de forma que cada ponto pertenca ao grupo cujo centroide (media)
esteja mais proximo segundo a distancia euclidiana ao quadrado.

O algoritmo alterna iterativamente entre dois passos principais ate convergir
(nenhum ponto mudar de cluster) ou atingir o numero maximo de iteracoes:
  1) Atribuicao (Assignment): para cada ponto i, calcula-se a distancia
     euclidiana ao quadrado ate cada um dos K centroides e atribui-se o ponto
     ao cluster mais proximo.
  2) Atualizacao (Update): recalcula-se cada centroide como a media aritmetica
     de todos os pontos atribuidos ao seu respectivo cluster.

Na versao CUDA (kmeans_cuda.cu):
  - Os dados (pontos, centroides, atribuicoes) sao copiados para a GPU uma
    unica vez antes do laco de iteracoes, evitando copias repetidas entre CPU
    e GPU. A cada iteracao, apenas a flag 'mudou' (4 bytes) volta para a CPU
    para verificar convergencia.
  - O passo de atribuicao e executado pelo kernel 'atribuir_clusters_kernel',
    onde cada thread da GPU processa um ponto em paralelo.
  - O passo de atualizacao e dividido em dois kernels:
      * 'acumular_clusters_kernel': cada thread soma as coordenadas do seu
        ponto ao acumulador do cluster usando atomicAdd para evitar condicoes
        de corrida.
      * 'atualizar_centroides_kernel': cada thread divide o somatorio pela
        quantidade de pontos do cluster para obter o novo centroide.

2. COMO COMPILAR
------------------------------------------------------------------------
- Versao CUDA (GPU):
    nvcc -O3 kmeans_cuda.cu -o kmeans_cuda

- Versao Sequencial (CPU) [preencher com o nome do arquivo]:
    gcc -O3 kmeans_seq.c -o kmeans_seq -lm

- Versao OpenMP (CPU) [preencher com o nome do arquivo]:
    gcc -O3 -fopenmp kmeans_omp.c -o kmeans_omp -lm

3. COMO EXECUTAR
------------------------------------------------------------------------
- Versao CUDA:
    ./kmeans_cuda <arquivo.csv> <K> [max_iter]

  Exemplo:
    ./kmeans_cuda dados.csv 10 100

  Parametros:
    <arquivo.csv> : base de dados numerica (suporta separadores ',' ou ';',
                    com ou sem cabecalho na primeira linha).
    <K>           : numero de clusters desejado.
    [max_iter]    : numero maximo de iteracoes (opcional, padrao: 100).

- Versao OpenMP (definindo o numero de threads no PARCODE):
    OMP_NUM_THREADS=1 ./kmeans_omp ...
    OMP_NUM_THREADS=2 ./kmeans_omp ...
    OMP_NUM_THREADS=4 ./kmeans_omp ...
    OMP_NUM_THREADS=8 ./kmeans_omp ...
    OMP_NUM_THREADS=16 ./kmeans_omp ...
    OMP_NUM_THREADS=32 ./kmeans_omp ...

4. BASE DE DADOS UTILIZADA
------------------------------------------------------------------------
Nome da base: Forest Covertype (UCI Machine Learning Repository - covtype.data)
Quantidade de pontos (N): 581012
Dimensoes (D): 55
Numero de clusters (K): 30 (max_iter = 100)

5. TEMPOS DE EXECUCAO E SPEEDUP (MEDIDOS NO SERVIDOR PARCODE)
------------------------------------------------------------------------
Versao Sequencial       : (a medir) s   | Speedup: 1.00x
OpenMP -  1 thread      : (a medir) s   | Speedup: -
OpenMP -  2 threads     : (a medir) s   | Speedup: -
OpenMP -  4 threads     : (a medir) s   | Speedup: -
OpenMP -  8 threads     : (a medir) s   | Speedup: -
OpenMP - 16 threads     : (a medir) s   | Speedup: -
OpenMP - 32 threads     : (a medir) s   | Speedup: -
CUDA (GPU - RTX 4060)   : 1.286984 s (kernels: 1.264623 s) | Speedup: (calcular apos medir sequencial)
