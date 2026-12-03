/*
 * k-means paralelo em OpenMP (CPU multicore)
 *
 * Mudancas em relacao a kmeans_seq.c:
 * - O laco de atribuicao virou um parallel for: cada thread fica com um
 *   bloco de pontos. O trabalho de cada ponto e o mesmo (K * D), entao
 *   schedule(static) divide o intervalo em fatias contiguas iguais.
 * - A flag de convergencia usa reduction(||:mudou). Cada thread tem uma
 *   copia privada e o OpenMP junta com OR logico no fim do laco, sem
 *   condicao de corrida.
 * - A atualizacao nao soma direto num vetor compartilhado. Isso geraria
 *   corrida (varios pontos do mesmo cluster) e, com critical/atomic,
 *   o speedup nao escala. Cada thread acumula numa faixa propria da
 *   memoria e so depois as faixas sao somadas.
 * - As faixas locais sao alinhadas em 64 bytes para evitar false sharing
 *   entre o fim do buffer de uma thread e o inicio da proxima.
 * - omp_set_dynamic(0) impede o runtime de entregar menos threads do que
 *   OMP_NUM_THREADS pediu.
 *
 * TEMPOS_MEDICAO_INICIO
 * Medido em 2026-12-02 21:14 | maquina: pc-laura
 * CPU: AMD Ryzen 5 8500G w/ Radeon 740M Graphics
 * GPU: NVIDIA GeForce RTX 4060
 * Base: N=581012 D=54 K=30 max_iter=100
 * versao sequencial: 39.308621 segundos | speedup 1.00x
 * versao paralela openmp (1 thread): 35.804994 segundos | speedup 1.10x
 * versao paralela openmp (2 threads): 19.842305 segundos | speedup 1.98x
 * versao paralela openmp (4 threads): 12.817576 segundos | speedup 3.07x
 * versao paralela openmp (8 threads): 8.345771 segundos | speedup 4.71x
 * versao paralela openmp (16 threads): 8.662783 segundos | speedup 4.54x
 * versao paralela openmp (32 threads): 7.552647 segundos | speedup 5.20x
 * versao cuda (parede, com copias): 1.174308 segundos | speedup 33.47x
 * versao cuda (eventos GPU, total com copias e memset): 1.172198 segundos
 * versao cuda (apenas kernels, diagnostico): 1.115768 segundos
 * TEMPOS_MEDICAO_FIM
 */

#ifdef _MSC_VER
#define _CRT_SECURE_NO_WARNINGS
#endif

#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <omp.h>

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

/* centroides iniciais espacados ao longo da base, iguais nas tres versoes */
static void inicializar_centroides(const float *pontos, float *centroides, int N, int D, int K) {
    for (int c = 0; c < K; c++) {
        int idx = (int) (((long long) c * N) / K);
        for (int d = 0; d < D; d++) {
            centroides[c * D + d] = pontos[idx * D + d];
        }
    }
}

/* sobe o tamanho ate o proximo multiplo de 16 (64 bytes em float ou em int) */
static int alinhar_16(int n) {
    return (n + 15) & ~15;
}

/*
 * Mesmo algoritmo de kmeans_seq.c, com os dois passos pesados repartidos
 * entre as threads. O tempo retornado e de relogio de parede (omp_get_wtime),
 * nao tempo de CPU somado: e esse numero que entra no speedup.
 */
static double kmeans_openmp(const float *pontos, float *centroides, int *atribuicoes,
                            int N, int D, int K, int max_iter,
                            int *iter_out, int *convergiu_out) {
    /* MUDANCA: fixa o numero de threads no valor de OMP_NUM_THREADS */
    omp_set_dynamic(0);
    int nthreads = omp_get_max_threads();
    printf("Threads OpenMP: %d\n", nthreads);

    int soma_stride = alinhar_16(K * D);
    int cont_stride = alinhar_16(K);

    float *somas_locais = (float *) calloc((size_t) nthreads * soma_stride, sizeof(float));
    int *contagens_locais = (int *) calloc((size_t) nthreads * cont_stride, sizeof(int));
    if (somas_locais == NULL || contagens_locais == NULL) {
        printf("Erro ao alocar acumuladores por thread.\n");
        exit(1);
    }

    for (int i = 0; i < N; i++) {
        atribuicoes[i] = -1;
    }

    double inicio = omp_get_wtime();

    int iter = 0;
    int mudou = 1;
    while (mudou && iter < max_iter) {
        mudou = 0;

        /*
         * MUDANCA: o for sequencial sobre os N pontos virou parallel for.
         * reduction(||:mudou) junta a flag de "algum ponto trocou de cluster".
         */
        #pragma omp parallel for schedule(static) reduction(||:mudou)
        for (int i = 0; i < N; i++) {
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
                mudou = 1;
            }
        }

        if (!mudou) {
            break;
        }

        /*
         * MUDANCA: cada thread zera e preenche so a sua faixa. Pontos
         * diferentes do mesmo cluster nao disputam o mesmo endereco.
         */
        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            float *soma_local = somas_locais + (size_t) tid * soma_stride;
            int *cont_local = contagens_locais + (size_t) tid * cont_stride;

            memset(soma_local, 0, (size_t) K * D * sizeof(float));
            memset(cont_local, 0, (size_t) K * sizeof(int));

            #pragma omp for schedule(static)
            for (int i = 0; i < N; i++) {
                int c = atribuicoes[i];
                cont_local[c]++;
                for (int d = 0; d < D; d++) {
                    soma_local[c * D + d] += pontos[i * D + d];
                }
            }
        }

        /*
         * MUDANCA: reducao das somas parciais. K e pequeno perto de N,
         * mas o laco tambem fica paralelo (um cluster por thread).
         * A ordem da soma muda com o numero de threads, entao o float
         * final pode diferir um pouco da versao sequencial.
         */
        #pragma omp parallel for schedule(static)
        for (int c = 0; c < K; c++) {
            int cont = 0;
            for (int t = 0; t < nthreads; t++) {
                cont += contagens_locais[(size_t) t * cont_stride + c];
            }
            if (cont == 0) {
                continue;
            }
            for (int d = 0; d < D; d++) {
                float total = 0.0f;
                for (int t = 0; t < nthreads; t++) {
                    total += somas_locais[(size_t) t * soma_stride + (size_t) c * D + d];
                }
                centroides[c * D + d] = total / (float) cont;
            }
        }

        iter++;
    }

    double tempo = omp_get_wtime() - inicio;

    *iter_out = iter;
    *convergiu_out = mudou ? 0 : 1;

    free(somas_locais);
    free(contagens_locais);
    return tempo;
}

static unsigned long checksum_atribuicoes(const int *atribuicoes, int N) {
    unsigned long soma = 0;
    for (int i = 0; i < N; i++) {
        soma += (unsigned long) atribuicoes[i];
    }
    return soma;
}

static void imprimir_centroides(const float *centroides, int K, int D) {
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
}

int main(int argc, char **argv) {
    if (argc < 3) {
        printf("Uso: %s <arquivo.csv> <K> [max_iter]\n", argv[0]);
        printf("Exemplo: OMP_NUM_THREADS=8 %s covtype_54.csv 30 100\n", argv[0]);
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

    int iter = 0;
    int convergiu = 0;
    double tempo = kmeans_openmp(pontos, centroides, atribuicoes, N, D, K, max_iter,
                                 &iter, &convergiu);
    int threads = omp_get_max_threads();

    if (convergiu) {
        printf("Convergiu na iteracao: %d\n", iter);
    } else {
        printf("Parou no maximo de iteracoes: %d\n", iter);
    }
    printf("Tempo OpenMP: %.6f segundos\n", tempo);
    printf("RESULTADO modo=omp tempo=%.6f iter=%d convergiu=%d checksum=%lu threads=%d N=%d D=%d K=%d max_iter=%d\n",
           tempo, iter, convergiu, checksum_atribuicoes(atribuicoes, N), threads, N, D, K, max_iter);

    imprimir_centroides(centroides, K, D);

    free(pontos);
    free(centroides);
    free(atribuicoes);
    return 0;
}
