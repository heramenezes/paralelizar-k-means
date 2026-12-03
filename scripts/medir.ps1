# Mede sequencial, OpenMP (1, 2, 4, 8, 16, 32) e CUDA, se nvcc existir.
# Uso:
#   powershell -ExecutionPolicy Bypass -File scripts/medir.ps1
#   powershell -ExecutionPolicy Bypass -File scripts/medir.ps1 -Csv covtype_54.csv -K 30 -MaxIter 100
#   powershell -ExecutionPolicy Bypass -File scripts/medir.ps1 -Teste

param(
    [string]$Csv = "covtype_54.csv",
    [int]$K = 30,
    [int]$MaxIter = 100,
    [switch]$Teste
)

$ErrorActionPreference = "Stop"
$raizProjeto = Split-Path -Parent $PSScriptRoot
Set-Location -Path $raizProjeto

function Get-PythonCommand {
    foreach ($nome in @("python", "python3")) {
        $cmd = Get-Command $nome -ErrorAction SilentlyContinue
        if ($cmd) { return $cmd.Source }
    }
    return $null
}

function Compilar {
    Write-Host "== Compilando =="
    gcc -O3 -std=c11 kmeans_seq.c -o kmeans_seq.exe -lm
    if ($LASTEXITCODE -ne 0) { throw "falha ao compilar kmeans_seq.c" }
    gcc -O3 -std=c11 -fopenmp kmeans_omp.c -o kmeans_omp.exe -lm
    if ($LASTEXITCODE -ne 0) { throw "falha ao compilar kmeans_omp.c" }
    $nvcc = Get-Command nvcc -ErrorAction SilentlyContinue
    if ($nvcc) {
        nvcc -O3 kmeans_cuda.cu -o kmeans_cuda.exe
        if ($LASTEXITCODE -ne 0) { throw "falha ao compilar kmeans_cuda.cu" }
    } else {
        Write-Host "nvcc nao encontrado. A versao CUDA fica de fora desta medicao."
    }
}

function Get-Covertype {
    if (Test-Path $Csv) { return }
    if ($Csv -ne "covtype_54.csv") {
        throw "Arquivo nao encontrado: $Csv"
    }
    Write-Host "== Baixando Forest Covertype (UCI) =="
    if (-not (Test-Path "covtype.data")) {
        $url = "https://archive.ics.uci.edu/ml/machine-learning-databases/covtype/covtype.data.gz"
        Invoke-WebRequest -Uri $url -OutFile "covtype.data.gz"
        if (Get-Command gzip -ErrorAction SilentlyContinue) {
            gzip -d -f covtype.data.gz
        } else {
            $entrada = [System.IO.File]::OpenRead((Join-Path $raizProjeto "covtype.data.gz"))
            $gzip = New-Object System.IO.Compression.GzipStream($entrada, [System.IO.Compression.CompressionMode]::Decompress)
            $saida = [System.IO.File]::Create((Join-Path $raizProjeto "covtype.data"))
            $gzip.CopyTo($saida)
            $saida.Close()
            $gzip.Close()
            $entrada.Close()
            Remove-Item "covtype.data.gz"
        }
    }
    $reader = [System.IO.StreamReader]::new((Join-Path $raizProjeto "covtype.data"))
    $writer = [System.IO.StreamWriter]::new((Join-Path $raizProjeto "covtype_54.csv"))
    try {
        while ($null -ne ($linha = $reader.ReadLine())) {
            $partes = $linha.Split(",")
            if ($partes.Length -ge 54) {
                $writer.WriteLine(($partes[0..53] -join ","))
            }
        }
    } finally {
        $writer.Close()
        $reader.Close()
    }
    Write-Host "Gerado covtype_54.csv (54 atributos, sem a coluna de classe)."
}

function Get-Checksum([string]$Texto) {
    $m = [regex]::Match($Texto, "checksum=(\d+)")
    if (-not $m.Success) { return "" }
    return $m.Groups[1].Value
}

if ($Teste) {
    $py = Get-PythonCommand
    if (-not $py) { throw "Python nao encontrado. Instale Python para o teste rapido." }
    & $py scripts/gerar_teste.py
    Compilar
    Write-Host "== Sequencial =="
    $seq = & .\kmeans_seq.exe teste_rapido.csv 4 20 | Out-String
    Write-Host $seq
    Write-Host "== OpenMP 1 thread =="
    $env:OMP_NUM_THREADS = "1"
    $env:OMP_PROC_BIND = "close"
    $omp = & .\kmeans_omp.exe teste_rapido.csv 4 20 | Out-String
    Write-Host $omp
    $csSeq = Get-Checksum $seq
    $csOmp = Get-Checksum $omp
    Write-Host "checksum seq=$csSeq omp1=$csOmp"
    if ($csSeq -ne $csOmp -or $csSeq -eq "") {
        throw "FALHOU: com 1 thread o checksum deveria bater com o sequencial."
    }
    Write-Host "OK: sequencial e OpenMP com 1 thread produziram as mesmas atribuicoes."
    exit 0
}

Get-Covertype
Compilar

$env:OMP_PROC_BIND = "close"
$log = New-Object System.Collections.Generic.List[string]
$log.Add("# medicao $(Get-Date -Format o)")
$log.Add("# csv=$Csv K=$K max_iter=$MaxIter")
$log.Add("")

function Rodar([string]$Titulo, [string]$Exe, [string[]]$ArgsExe) {
    Write-Host $Titulo
    $log.Add($Titulo)
    & $Exe @ArgsExe | Tee-Object -Variable saida | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "comando falhou: $Exe" }
    foreach ($linha in $saida) { $log.Add([string]$linha) }
    $log.Add("")
}

Rodar "## sequencial" ".\kmeans_seq.exe" @($Csv, "$K", "$MaxIter")
foreach ($t in @(1, 2, 4, 8, 16, 32)) {
    $env:OMP_NUM_THREADS = "$t"
    Rodar "## openmp $t" ".\kmeans_omp.exe" @($Csv, "$K", "$MaxIter")
}
if (Test-Path ".\kmeans_cuda.exe") {
    Rodar "## cuda" ".\kmeans_cuda.exe" @($Csv, "$K", "$MaxIter")
}

$caminhoLog = Join-Path $raizProjeto "resultados_medicao.txt"
Set-Content -Path $caminhoLog -Value $log -Encoding utf8
Write-Host ""
Write-Host "Log salvo em $caminhoLog"

$py = Get-PythonCommand
if ($py) {
    & $py scripts/registrar_tempos.py $caminhoLog
    if ($LASTEXITCODE -ne 0) { throw "registrar_tempos.py falhou" }
} else {
    Write-Host "Python nao encontrado. Copie as linhas RESULTADO de resultados_medicao.txt para o readme e para o topo dos fontes."
}

$linhaTempo = $log | Where-Object { $_ -like "Tempo sequencial:*" } | Select-Object -Last 1
if ($linhaTempo) {
    $partes = $linhaTempo.Split(" ", [System.StringSplitOptions]::RemoveEmptyEntries)
    $tseq = [double]$partes[2]
    if ($tseq -lt 10.0) {
        Write-Host ""
        Write-Host "AVISO: tempo sequencial = ${tseq}s, abaixo dos 10s pedidos no enunciado."
        Write-Host "Rode de novo com mais iteracoes, por exemplo:"
        Write-Host "  powershell -ExecutionPolicy Bypass -File scripts/medir.ps1 -Csv $Csv -K $K -MaxIter 300"
    }
}
