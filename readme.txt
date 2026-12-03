========================================================================
TRABALHO DE COMPUTACAO PARALELA - K-MEANS (SEQUENCIAL, OPENMP E CUDA)
========================================================================

Este arquivo e o que o enunciado pede (readme.txt). Leia a secao 6 primeiro
se voce for a pessoa que vai rodar na maquina com GPU: um comando mede tudo
e preenche os tempos no topo dos fontes e nesta tabela.

1. O QUE E A APLICACAO
------------------------------------------------------------------------
K-means (algoritmo de Lloyd) agrupa N pontos de dimensao D em K grupos.
Cada ponto fica no grupo cujo centroide esta mais perto. A distancia usada
e a euclidiana ao quadrado (sem raiz, porque so a ordem importa).

Cada iteracao tem dois passos:

  1) Atribuicao: para cada ponto, calcula a distancia ate os K centroides
     e guarda o indice do mais proximo.
  2) Atualizacao: cada centroide vira a media dos pontos do seu grupo.
     Grupo vazio nao muda o centroide.

Para quando nenhum ponto troca de grupo, ou quando chega em max_iter.
Os centroides iniciais nao sao aleatorios: o centroide c copia o ponto de
indice (c * N) / K. Assim as tres versoes comecam do mesmo lugar e a
comparacao de tempo nao depende de sorteio.

O tempo das versoes CPU e so o laco do algoritmo; leitura do CSV,
inicializacao e alocacoes ficam de fora. A CUDA informa o tempo de parede
desde a copia inicial para a GPU ate a copia final para o host, incluindo
transferencias e sincronizacoes. Tambem imprime o tempo total registrado por
eventos CUDA e o acumulado dos kernels como diagnosticos; estes dois ultimos
nao sao usados para calcular speedup.

2. O QUE FOI IMPLEMENTADO
------------------------------------------------------------------------
kmeans_seq.c    versao sequencial em C. Referencia do speedup.
kmeans_omp.c    mesma conta, paralelizada com OpenMP na CPU.
kmeans_cuda.cu  mesma conta, paralelizada com CUDA na GPU.
scripts/medir.sh compila, baixa a base se precisar, mede e grava os tempos.
                Use este na maquina Linux / WSL / PARCODE.
scripts/medir.ps1 o mesmo, no Windows (PowerShell).
scripts/registrar_tempos.py
                chamado pelos scripts acima. Nao roda o algoritmo; so
                escreve os tempos no topo dos .c/.cu e na secao 8 daqui.
Makefile        atalho de compilacao no Linux.
scripts/gerar_teste.py so gera o CSV pequeno do teste rapido. Nao entra na medicao.

As tres versoes foram compiladas com otimizacao -O3. Os tempos abaixo foram
medidos na mesma maquina WSL 2 com acesso a GPU; ao repetir a medicao, use
sempre o mesmo computador para evitar comparar hardware diferente.

3. O QUE MUDOU NA PARALELIZACAO
------------------------------------------------------------------------
OpenMP (kmeans_omp.c), em relacao ao sequencial:

  - O for dos N pontos na atribuicao virou
    #pragma omp parallel for schedule(static).
    Cada ponto custa K * D operacoes, entao a divisao estatica em fatias
    iguais e suficiente. schedule(dynamic) so adicionaria overhead.
  - A flag "mudou" usa reduction(||:mudou). Cada thread marca a sua copia
    e o OpenMP faz um OR no fim. Sem isso, duas threads escrevendo a mesma
    flag seria condicao de corrida.
  - A media do centroide NAO usa atomic na CPU. Atomic no somatorio de
    dezenas de milhoes de pontos serializa o passo e o speedup nao escala.
    Cada thread soma numa faixa propria (alinhada em 64 bytes para nao
    sofrer false sharing) e so depois as faixas sao reduzidas.
  - omp_set_dynamic(0) impede o runtime de ignorar OMP_NUM_THREADS.
  - O relogio e omp_get_wtime (tempo de parede). clock() somaria o tempo
    de todas as CPUs e o speedup sairia perto de 1.

CUDA (kmeans_cuda.cu), em relacao ao sequencial:

  - atribuir_clusters_kernel: 1 thread por ponto, no lugar do for de N.
  - acumular_clusters_kernel: 1 thread por ponto. A soma do centroide usa
    atomicAdd, porque muitas threads caem no mesmo cluster.
  - atualizar_centroides_kernel: 1 thread por centroide.
  - Os pontos sobem para a GPU uma vez. No meio do laco so volta a flag
    mudou (4 bytes), para decidir se continua.

Os comentarios "MUDANCA" estao ao lado de cada trecho no codigo.

4. COMO COMPILAR
------------------------------------------------------------------------
Linux, WSL ou PARCODE, na pasta do projeto:

    gcc -O3 -std=c11 kmeans_seq.c -o kmeans_seq -lm
    gcc -O3 -std=c11 -fopenmp kmeans_omp.c -o kmeans_omp -lm
    nvcc -O3 kmeans_cuda.cu -o kmeans_cuda

Ou: make

Use -O3 nas tres. Medir sem otimizacao deixa a versao sequencial
artificialmente lenta e infla o speedup.

Windows, com gcc (MinGW) e, para a GPU, nvcc no PATH:

    gcc -O3 -std=c11 kmeans_seq.c -o kmeans_seq.exe -lm
    gcc -O3 -std=c11 -fopenmp kmeans_omp.c -o kmeans_omp.exe -lm
    nvcc -O3 kmeans_cuda.cu -o kmeans_cuda.exe

Se o nvcc reclamar da arquitetura da placa, compile de novo com a
arquitetura dela, por exemplo uma RTX 30/40:

    nvcc -O3 -arch=sm_86 kmeans_cuda.cu -o kmeans_cuda

sm_86 e Ampere (RTX 30). sm_89 e Ada (RTX 40). Na duvida, veja a placa
com nvidia-smi e a tabela de compute capability da NVIDIA.

5. BASE DE DADOS
------------------------------------------------------------------------
Forest Covertype, UCI Machine Learning Repository.
O arquivo original tem 581012 linhas e 55 colunas. A ultima coluna e a
classe da arvore (dado supervisionado). O K-means nao usa rotulo, entao
ela e removida. O CSV usado no experimento tem:

    N = 581012 pontos
    D = 54 dimensoes
    K = 30 clusters
    max_iter = 100

Com K = 30 o algoritmo atingiu o limite de 100 iteracoes nas tres versoes.
Na medicao atual, a sequencial levou 39,308621 s e a CUDA levou 1,174308 s
de parede (33,47x). A sequencial supera os 10 segundos pedidos no enunciado.
Se em outro servidor ficar abaixo de 10 s, aumente max_iter (300, por
exemplo) e rode as tres versoes de novo com o mesmo valor.

Baixar na mao (Linux):

    wget https://archive.ics.uci.edu/ml/machine-learning-databases/covtype/covtype.data.gz
    gunzip covtype.data.gz
    cut -d',' -f1-54 covtype.data > covtype_54.csv

Se o wget falhar, o zip novo da UCI e:
https://archive.ics.uci.edu/static/public/31/covertype.zip
O script scripts/medir.sh baixa e corta sozinho quando covtype_54.csv ainda nao existe.

6. COMO MEDIR NA MAQUINA COM GPU (FACA ISTO)
------------------------------------------------------------------------
Entre na pasta do projeto. Os tres programas e o nvcc precisam estar
nessa maquina. Nao misture tempo de CPU de um notebook com tempo de GPU
de outro computador.

Linux / WSL:

    bash scripts/medir.sh covtype_54.csv 30 100

Windows (PowerShell):

    powershell -ExecutionPolicy Bypass -File scripts/medir.ps1 -Csv covtype_54.csv -K 30 -MaxIter 100

O script:

  1. baixa o Covertype se o CSV nao existir;
  2. compila as tres versoes (CUDA so se nvcc estiver no PATH);
  3. roda a sequencial e a OpenMP com 1, 2, 4, 8, 16 e 32 threads;
  4. roda a CUDA;
  5. grava o log em resultados_medicao.txt;
  6. chama scripts/registrar_tempos.py, que preenche o comentario do topo de
     kmeans_seq.c, kmeans_omp.c e kmeans_cuda.cu e a tabela da secao 8.

Precisa de Python 3 so para o passo 6. Sem Python, o log ainda fica
salvo: copie as linhas que comecam com RESULTADO para a tabela.

A sequencial com essa base pode levar alguns minutos. OpenMP com 1 thread
custa quase o mesmo. 16 e 32 threads so aceleram de verdade se a CPU tiver
nucleos suficientes; o script mesmo assim mede todos, porque o enunciado
pede esses seis valores.

Se o aviso "abaixo de 10 segundos" aparecer:

    bash scripts/medir.sh covtype_54.csv 30 300

Isso substitui a tabela anterior. Confira no topo de kmeans_seq.c se a
data, o nome da maquina, N, D, K e max_iter batem com a execucao.

7. COMO RODAR NA MAO
------------------------------------------------------------------------
Os tres aceitam os mesmos argumentos:

    ./kmeans_seq  <arquivo.csv> <K> [max_iter]
    ./kmeans_omp  <arquivo.csv> <K> [max_iter]
    ./kmeans_cuda <arquivo.csv> <K> [max_iter]

max_iter padrao: 100. Separador do CSV: virgula, ponto e virgula ou tab.
Se a primeira linha nao for numero, ela e tratada como cabecalho.

OpenMP, uma medicao por vez:

    OMP_NUM_THREADS=1  ./kmeans_omp covtype_54.csv 30 100
    OMP_NUM_THREADS=2  ./kmeans_omp covtype_54.csv 30 100
    OMP_NUM_THREADS=4  ./kmeans_omp covtype_54.csv 30 100
    OMP_NUM_THREADS=8  ./kmeans_omp covtype_54.csv 30 100
    OMP_NUM_THREADS=16 ./kmeans_omp covtype_54.csv 30 100
    OMP_NUM_THREADS=32 ./kmeans_omp covtype_54.csv 30 100

No Windows troque ./kmeans_omp por .\kmeans_omp.exe e defina a variavel
antes, por exemplo: $env:OMP_NUM_THREADS = "8"

Cada programa imprime N, D, K, quantas iteracoes rodou, os tempos e uma
linha RESULTADO com um checksum das atribuicoes. Essa linha e o que o
script le. Os cinco primeiros centroides aparecem no final para conferencia
visual.

8. TEMPOS DE EXECUCAO E SPEEDUP
------------------------------------------------------------------------
Speedup = tempo sequencial / tempo da versao. A linha sequencial e 1.00x.
Preencha rodando a secao 6 na maquina de teste. Nao complete a mao com o
numero antigo da RTX 4060.

O speedup CUDA usa o tempo de parede medido por std::chrono::steady_clock,
desde a copia inicial para a GPU ate a copia final para o host. Esse intervalo
inclui transferencias e sincronizacoes, mas exclui leitura do CSV, alocacoes e
liberacoes de memoria. O tempo por eventos CUDA e o acumulado dos kernels sao
informativos e nao sao usados no speedup, pois medem apenas tempo de dispositivo.

TEMPOS_MEDICAO_INICIO
Medido em 2026-12-02 21:14 | maquina: pc-laura
CPU: AMD Ryzen 5 8500G w/ Radeon 740M Graphics
GPU: NVIDIA GeForce RTX 4060
Base: N=581012 D=54 K=30 max_iter=100
versao sequencial: 39.308621 segundos | speedup 1.00x
versao paralela openmp (1 thread): 35.804994 segundos | speedup 1.10x
versao paralela openmp (2 threads): 19.842305 segundos | speedup 1.98x
versao paralela openmp (4 threads): 12.817576 segundos | speedup 3.07x
versao paralela openmp (8 threads): 8.345771 segundos | speedup 4.71x
versao paralela openmp (16 threads): 8.662783 segundos | speedup 4.54x
versao paralela openmp (32 threads): 7.552647 segundos | speedup 5.20x
versao cuda (parede, com copias): 1.174308 segundos | speedup 33.47x
versao cuda (eventos GPU, total com copias e memset): 1.172198 segundos
versao cuda (apenas kernels, diagnostico): 1.115768 segundos
TEMPOS_MEDICAO_FIM

9. TESTE RAPIDO ANTES DA BASE GRANDE
------------------------------------------------------------------------
Confere se o OpenMP com 1 thread produz as mesmas atribuicoes do
sequencial, numa base sintetica de 4000 pontos. Nao grava tempo nenhum
no relatorio.

Linux:

    bash scripts/medir.sh --teste

Windows:

    powershell -ExecutionPolicy Bypass -File scripts/medir.ps1 -Teste

A saida tem que terminar com "OK". Se terminar com "FALHOU", nao use
essa copia para medir: a paralela nao esta reproduzindo o sequencial.

Com 2 ou mais threads o checksum PODE mudar um pouco. A soma de float
nao e associativa: a ordem em que as threads acumulam o centroide altera
os bits baixos da media, e um ponto na fronteira de dois grupos pode
trocar de rotulo. O numero de iteracoes e o formato da saida devem
continuar iguais. Isso e esperado e da para explicar na entrevista.

10. COMO LER O SPEEDUP NA ENTREVISTA
------------------------------------------------------------------------
OpenMP com 1 thread deve ficar perto do sequencial (as vezes um pouco
mais lento, pelo custo de criar o time de threads). De 2 a 8 threads o
tempo deve cair de forma visivel se a CPU tiver esses nucleos. O ganho
nao chega a ser linear o tempo todo: a reducao dos centroides e pequena,
mas a base inteira passa pela memoria a cada iteracao, e em algum ponto
o limite vira a banda de memoria, nao a conta.

16 e 32 threads acima do numero de nucleos fisicos passam a dividir os
mesmos nucleos (hyperthreading). E normal o speedup estacionar ou ate
piorar um pouco. Anote quantos nucleos fisicos a maquina tem
(lscpu, ou o Gerenciador de Tarefas) e comente isso junto da tabela.

A CUDA deve ficar bem abaixo da sequencial nesta base. Use o tempo
"total" para o speedup que vai no relatorio, e deixe o tempo "apenas
kernels" do lado, para mostrar quanto foi transferencia e quanto foi
conta. O enunciado nao pede varrer tamanho de bloco; o codigo usa 256
threads por bloco.
