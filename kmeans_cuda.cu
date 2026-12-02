/*
 * k-means paralelo em CUDA
 *
 * Mudancas em relacao a kmeans_seq.c:
 * - atribuir_clusters_kernel: o for dos N pontos vira 1 thread por ponto.
 * - acumular_clusters_kernel: o somatorio do centroide usa atomicAdd, senao
 *   varias threads escreveriam no mesmo cluster ao mesmo tempo.
 * - atualizar_centroides_kernel: 1 thread por centroide, no lugar do for de K.
 * - pontos e centroides sobem para a GPU uma vez; a cada iteracao so a flag
 *   mudou (4 bytes) volta para a CPU.
 *
 * TEMPOS_MEDICAO_INICIO
 * Medido em 2026-12-02 17:34 | maquina: pc-laura
 * CPU: AMD Ryzen 5 8500G w/ Radeon 740M Graphics
 * GPU: NVIDIA GeForce RTX 4060
 * Base: N=581012 D=54 K=30 max_iter=100
 * versao sequencial: 40.797530 segundos | speedup 1.00x
 * versao paralela openmp (1 thread): 40.086331 segundos | speedup 1.02x
 * versao paralela openmp (2 threads): 21.839960 segundos | speedup 1.87x
 * versao paralela openmp (4 threads): 13.639965 segundos | speedup 2.99x
 * versao paralela openmp (8 threads): 8.423752 segundos | speedup 4.84x
 * versao paralela openmp (16 threads): 8.782879 segundos | speedup 4.65x
 * versao paralela openmp (32 threads): 7.837906 segundos | speedup 5.21x
 * versao cuda (total, com copias e memset): 1.177407 segundos | speedup 34.65x
 * versao cuda (apenas kernels): 1.123834 segundos | speedup 36.30x
 * TEMPOS_MEDICAO_FIM
 */

#include <cuda_runtime.h>
#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void check_cuda(cudaError_t error) {
    if (error != cudaSuccess) {
        printf("Erro CUDA: %s\n", cudaGetErrorString(error));
        exit(1);
    }
}

/* cada thread cuida de um ponto i no lugar do laco sequencial */
__global__ void atribuir_clusters_kernel(const float *pontos, const float *centroides,
                                         int *atribuicoes, int *mudou,
                                         int N, int D, int K) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < N) {
        int melhor_cluster = 0;
        float menor_dist = FLT_MAX;

        for (int c = 0; c < K; c++) {
            float dist = 0.0f;
            for (int d = 0; d < D; d++) {
                float diff = pontos[i * D + d] - centroides[c * D + d];
                dist += diff * diff;
            }

            if (dist < menor_dist) {
                menor_dist = dist;
                melhor_cluster = c;
            }
        }

        if (atribuicoes[i] != melhor_cluster) {
            atribuicoes[i] = melhor_cluster;
            atomicExch(mudou, 1);
        }
    }
}

/* usa atomicadd para evitar condicao de corrida quando threads somam no mesmo cluster */
__global__ void acumular_clusters_kernel(const float *pontos, const int *atribuicoes,
                                         float *soma_centroides, int *contagem,
                                         int N, int D) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < N) {
        int c = atribuicoes[i];
        atomicAdd(&contagem[c], 1);

        for (int d = 0; d < D; d++) {
            atomicAdd(&soma_centroides[c * D + d], pontos[i * D + d]);
        }
    }
}

/* cada thread recalcula a media de um centroide c */
__global__ void atualizar_centroides_kernel(float *centroides, const float *soma_centroides,
                                            const int *contagem, int K, int D) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;

    if (c < K && contagem[c] > 0) {
        for (int d = 0; d < D; d++) {
            centroides[c * D + d] = soma_centroides[c * D + d] / contagem[c];
        }
    }
}

/* verifica se a primeira linha do csv e um cabecalho de texto */
static int eh_cabecalho(const char *linha) {
    char copia[32768];
    strncpy(copia, linha, sizeof(copia) - 1);
    copia[sizeof(copia) - 1] = '\0';

    char *token = strtok(copia, ",;\t\r\n");
    if (token == NULL) {
        return 0;
    }

    char *fim = NULL;
    strtof(token, &fim);
    return (fim == token);
}

static int contar_colunas(const char *linha) {
    int cols = 0;
    char copia[32768];
    strncpy(copia, linha, sizeof(copia) - 1);
    copia[sizeof(copia) - 1] = '\0';

    char *token = strtok(copia, ",;\t\r\n");
    while (token != NULL) {
        cols++;
        token = strtok(NULL, ",;\t\r\n");
    }
    return cols;
}

static float *carregar_csv(const char *caminho, int *N_out, int *D_out) {
    FILE *fp = fopen(caminho, "r");
    if (fp == NULL) {
        printf("Erro ao abrir o arquivo: %s\n", caminho);
        exit(1);
    }

    char linha[32768];
    int pular_cabecalho = 0;
    int N = 0;
    int D = 0;

    // primeira passada: descobre quantidade de pontos e dimensoes
    if (fgets(linha, sizeof(linha), fp) != NULL) {
        if (eh_cabecalho(linha)) {
            pular_cabecalho = 1;
        } else {
            D = contar_colunas(linha);
            if (D > 0) {
                N++;
            }
        }
    }

    while (fgets(linha, sizeof(linha), fp) != NULL) {
        int cols = contar_colunas(linha);
        if (cols > 0) {
            if (D == 0) {
                D = cols;
            }
            N++;
        }
    }

    if (N == 0 || D == 0) {
        printf("Arquivo CSV vazio ou invalido.\n");
        fclose(fp);
        exit(1);
    }

    float *pontos = (float *) malloc((size_t) N * D * sizeof(float));
    if (pontos == NULL) {
        printf("Erro ao alocar memoria para os pontos.\n");
        fclose(fp);
        exit(1);
    }

    // segunda passada: preenche o vetor de pontos
    rewind(fp);
    if (pular_cabecalho && fgets(linha, sizeof(linha), fp) == NULL) {
        printf("Erro ao ler cabecalho do arquivo.\n");
        free(pontos);
        fclose(fp);
        exit(1);
    }

    int i = 0;
    while (fgets(linha, sizeof(linha), fp) != NULL && i < N) {
        char *token = strtok(linha, ",;\t\r\n");
        if (token == NULL) {
            continue;
        }
        for (int d = 0; d < D; d++) {
            if (token != NULL) {
                pontos[i * D + d] = strtof(token, NULL);
                token = strtok(NULL, ",;\t\r\n");
            } else {
                pontos[i * D + d] = 0.0f;
            }
        }
        i++;
    }

    fclose(fp);
    *N_out = N;
    *D_out = D;
    return pontos;
}

static void inicializar_centroides(const float *pontos, float *centroides, int N, int D, int K) {
    for (int c = 0; c < K; c++) {
        int idx = (int) (((long long) c * N) / K);
        for (int d = 0; d < D; d++) {
            centroides[c * D + d] = pontos[idx * D + d];
        }
    }
}

static void kmeans_cuda(const float *pontos, float *centroides, int *atribuicoes,
                        int N, int D, int K, int max_iter) {
    size_t tam_pontos = (size_t) N * D * sizeof(float);
    size_t tam_centroides = (size_t) K * D * sizeof(float);
    size_t tam_atrib = (size_t) N * sizeof(int);
    size_t tam_contagem = (size_t) K * sizeof(int);

    float *d_pontos = NULL;
    float *d_centroides = NULL;
    float *d_soma_centroides = NULL;
    int *d_atribuicoes = NULL;
    int *d_contagem = NULL;
    int *d_mudou = NULL;

    // aloca memoria na gpu
    check_cuda(cudaMalloc((void **) &d_pontos, tam_pontos));
    check_cuda(cudaMalloc((void **) &d_centroides, tam_centroides));
    check_cuda(cudaMalloc((void **) &d_soma_centroides, tam_centroides));
    check_cuda(cudaMalloc((void **) &d_atribuicoes, tam_atrib));
    check_cuda(cudaMalloc((void **) &d_contagem, tam_contagem));
    check_cuda(cudaMalloc((void **) &d_mudou, sizeof(int)));

    cudaEvent_t start, stop, start_kernels, stop_kernels;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventCreate(&start_kernels);
    cudaEventCreate(&stop_kernels);

    cudaEventRecord(start);

    // copia os dados para a gpu uma unica vez antes do laco
    check_cuda(cudaMemcpy(d_pontos, pontos, tam_pontos, cudaMemcpyHostToDevice));
    check_cuda(cudaMemcpy(d_centroides, centroides, tam_centroides, cudaMemcpyHostToDevice));
    check_cuda(cudaMemset(d_atribuicoes, -1, tam_atrib));

    int block_size = 256;
    dim3 dimBlock(block_size, 1, 1);
    dim3 dimGridN((N + block_size - 1) / block_size, 1, 1);
    dim3 dimGridK((K + block_size - 1) / block_size, 1, 1);

    float ms_total = 0.0f;
    float ms_kernels = 0.0f;
    float ms_etapa = 0.0f;

    int iter = 0;
    int mudou = 1;
    while (mudou && iter < max_iter) {
        check_cuda(cudaMemset(d_mudou, 0, sizeof(int)));

        cudaEventRecord(start_kernels);
        atribuir_clusters_kernel<<<dimGridN, dimBlock>>>(d_pontos, d_centroides,
                                                         d_atribuicoes, d_mudou,
                                                         N, D, K);
        check_cuda(cudaGetLastError());
        cudaEventRecord(stop_kernels);
        cudaEventSynchronize(stop_kernels);
        cudaEventElapsedTime(&ms_etapa, start_kernels, stop_kernels);
        ms_kernels += ms_etapa;

        // copia apenas a flag mudou para checar convergencia na cpu
        check_cuda(cudaMemcpy(&mudou, d_mudou, sizeof(int), cudaMemcpyDeviceToHost));
        if (!mudou) {
            break;
        }

        check_cuda(cudaMemset(d_soma_centroides, 0, tam_centroides));
        check_cuda(cudaMemset(d_contagem, 0, tam_contagem));

        cudaEventRecord(start_kernels);
        acumular_clusters_kernel<<<dimGridN, dimBlock>>>(d_pontos, d_atribuicoes,
                                                         d_soma_centroides, d_contagem,
                                                         N, D);
        check_cuda(cudaGetLastError());

        atualizar_centroides_kernel<<<dimGridK, dimBlock>>>(d_centroides, d_soma_centroides,
                                                            d_contagem, K, D);
        check_cuda(cudaGetLastError());
        cudaEventRecord(stop_kernels);
        cudaEventSynchronize(stop_kernels);
        cudaEventElapsedTime(&ms_etapa, start_kernels, stop_kernels);
        ms_kernels += ms_etapa;

        iter++;
    }

    // copia o resultado final de volta para a cpu
    check_cuda(cudaMemcpy(centroides, d_centroides, tam_centroides, cudaMemcpyDeviceToHost));
    check_cuda(cudaMemcpy(atribuicoes, d_atribuicoes, tam_atrib, cudaMemcpyDeviceToHost));

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&ms_total, start, stop);

    unsigned long checksum = 0;
    for (int i = 0; i < N; i++) {
        checksum += (unsigned long) atribuicoes[i];
    }

    if (!mudou) {
        printf("Convergiu na iteracao: %d\n", iter);
    } else {
        printf("Parou no maximo de iteracoes: %d\n", iter);
    }
    printf("Tempo CUDA (apenas kernels): %.6f segundos\n", ms_kernels / 1000.0f);
    printf("Tempo CUDA (total com copias e memset): %.6f segundos\n", ms_total / 1000.0f);
    printf("RESULTADO modo=cuda tempo=%.6f tempo_kernels=%.6f iter=%d convergiu=%d checksum=%lu threads=0 N=%d D=%d K=%d max_iter=%d\n",
           ms_total / 1000.0f, ms_kernels / 1000.0f, iter, mudou ? 0 : 1, checksum, N, D, K, max_iter);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaEventDestroy(start_kernels);
    cudaEventDestroy(stop_kernels);

    cudaFree(d_pontos);
    cudaFree(d_centroides);
    cudaFree(d_soma_centroides);
    cudaFree(d_atribuicoes);
    cudaFree(d_contagem);
    cudaFree(d_mudou);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        printf("Uso: %s <arquivo.csv> <K> [max_iter]\n", argv[0]);
        printf("Exemplo: %s dados.csv 10 100\n", argv[0]);
        return 1;
    }

    const char *arquivo = argv[1];
    int K = atoi(argv[2]);
    int max_iter = (argc >= 4) ? atoi(argv[3]) : 100;

    if (K <= 0 || max_iter <= 0) {
        printf("K e max_iter devem ser maiores que zero.\n");
        return 1;
    }

    int N = 0;
    int D = 0;
    float *pontos = carregar_csv(arquivo, &N, &D);

    if (K > N) {
        printf("Erro: K (%d) nao pode ser maior que N (%d).\n", K, N);
        free(pontos);
        return 1;
    }

    printf("Base carregada: N = %d pontos, D = %d dimensoes, K = %d clusters\n", N, D, K);

    float *centroides = (float *) malloc((size_t) K * D * sizeof(float));
    int *atribuicoes = (int *) malloc((size_t) N * sizeof(int));
    if (centroides == NULL || atribuicoes == NULL) {
        printf("Erro ao alocar memoria no host.\n");
        free(pontos);
        free(centroides);
        free(atribuicoes);
        return 1;
    }

    inicializar_centroides(pontos, centroides, N, D, K);
    kmeans_cuda(pontos, centroides, atribuicoes, N, D, K, max_iter);

    printf("\nPrimeiros centroides finais:\n");
    int mostrar = (K < 5) ? K : 5;
    for (int c = 0; c < mostrar; c++) {
        printf("Centroide %d: [", c);
        int dims_mostrar = (D < 5) ? D : 5;
        for (int d = 0; d < dims_mostrar; d++) {
            printf("%.4f%s", centroides[c * D + d], (d < dims_mostrar - 1) ? ", " : "");
        }
        if (D > 5) {
            printf(", ...");
        }
        printf("]\n");
    }

    free(pontos);
    free(centroides);
    free(atribuicoes);

    return 0;
}
