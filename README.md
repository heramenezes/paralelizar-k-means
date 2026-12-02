# K-means sequencial, OpenMP e CUDA

Trabalho de computação paralela. As instruções de compilação, a base Covertype, o teste rápido e a medição dos tempos estão em [readme.txt](readme.txt) (arquivo pedido no enunciado).

Na máquina com GPU:

```bash
bash medir.sh covtype_54.csv 30 100
```

No Windows:

```powershell
powershell -ExecutionPolicy Bypass -File medir.ps1 -Csv covtype_54.csv -K 30 -MaxIter 100
```

Antes da base grande, `bash medir.sh --teste` confere se OpenMP com 1 thread reproduz o sequencial.
