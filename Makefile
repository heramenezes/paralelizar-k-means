CC = gcc
CFLAGS = -O3 -std=c11
OMPFLAGS = -O3 -std=c11 -fopenmp

.PHONY: all clean

all: kmeans_seq kmeans_omp kmeans_cuda

kmeans_seq: kmeans_seq.c
	$(CC) $(CFLAGS) kmeans_seq.c -o kmeans_seq -lm

kmeans_omp: kmeans_omp.c
	$(CC) $(OMPFLAGS) kmeans_omp.c -o kmeans_omp -lm

kmeans_cuda: kmeans_cuda.cu
	nvcc -O3 kmeans_cuda.cu -o kmeans_cuda

clean:
	rm -f kmeans_seq kmeans_omp kmeans_cuda kmeans_seq.exe kmeans_omp.exe kmeans_cuda.exe
