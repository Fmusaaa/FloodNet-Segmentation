<#
.SYNOPSIS
  Jalankan training FloodNet sebagai proses latar di Windows (PRD 7.3, penyesuaian B di PRD 20).

.DESCRIPTION
  Aksi:
    start   Mulai training di latar. Bawaan: `floodnet train --all` (9 run, TANPA evaluasi test).
            Log ditulis ke logs\train_<waktu>.log (+ .err.log untuk peringatan/galat).
    status  Apakah proses masih jalan, tabel `floodnet status`, GPU, memori, dan baris log terakhir.
    log     Ikuti log secara langsung. Ctrl+C hanya berhenti menonton; training tetap jalan.
    stop    Hentikan training. Epoch yang sedang berjalan hilang; `start` lagi melanjutkan dari last.pt.

  Proses latar tidak terikat ke jendela terminal: terminal boleh ditutup.
  Bila training terputus (laptop mati, restart, stop), jalankan `start` lagi: trainer membaca
  last.pt tiap run dan meneruskan dari epoch terakhir yang tersimpan; run yang sudah selesai dilewati.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\train_windows.ps1 start
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\train_windows.ps1 status
#>
[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [ValidateSet('start', 'status', 'log', 'stop')]
    [string]$Action = 'status',

    # Argumen untuk floodnet. Bawaan: latih semua run sesuai configs/base.yaml.
    [string[]]$FloodnetArgs = @('train', '--all'),

    # Batas peringatan sisa memori virtual (commit), dalam GB. Hanya peringatan, tidak memblokir.
    [double]$MinFreeCommitGB = 6
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root '.venv\Scripts\python.exe'
$LogDir = Join-Path $Root 'logs'
$PidFile = Join-Path $LogDir 'train.pid'

function Get-TrainingProcess {
    # Proses dari train.pid, hanya bila masih hidup DAN memang proses floodnet (PID bisa dipakai ulang Windows).
    if (-not (Test-Path $PidFile)) { return $null }
    $procId = 0
    if (-not [int]::TryParse((Get-Content $PidFile -Raw).Trim(), [ref]$procId)) { return $null }
    $p = Get-CimInstance Win32_Process -Filter "ProcessId=$procId"
    if ($p -and $p.CommandLine -match 'floodnet_seg') { return $p }
    return $null
}

function Get-LatestLog {
    if (-not (Test-Path $LogDir)) { return $null }
    Get-ChildItem $LogDir -Filter 'train_*.log' |
        Where-Object { $_.Name -notlike '*.err.log' } |
        Sort-Object LastWriteTime | Select-Object -Last 1
}

function Show-Resources {
    $os = Get-CimInstance Win32_OperatingSystem
    $freeCommit = $os.FreeVirtualMemory / 1MB
    $freeRam = $os.FreePhysicalMemory / 1MB
    Write-Host ("Memori: RAM bebas {0:N1} GB; sisa memori virtual (commit) {1:N1} GB" -f $freeRam, $freeCommit)
    $battery = Get-CimInstance Win32_Battery
    if ($battery) {
        $onAc = $battery.BatteryStatus -eq 2
        Write-Host ("Daya: {0} (baterai {1}%)" -f $(if ($onAc) { 'tercolok listrik' } else { 'BATERAI' }),
            $battery.EstimatedChargeRemaining)
    }
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        $gpu = & nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader,nounits
        $f = ($gpu | Select-Object -First 1) -split ',\s*'
        Write-Host ("GPU: pemakaian {0}%, VRAM {1}/{2} MB, suhu {3} C" -f $f[0], $f[1], $f[2], $f[3])
    }
    return @{ FreeCommitGB = $freeCommit; OnBattery = ($battery -and $battery.BatteryStatus -ne 2) }
}

function Start-Training {
    $running = Get-TrainingProcess
    if ($running) {
        Write-Host "Training sudah berjalan (PID $($running.ProcessId)). Cek dengan aksi 'status'."
        return
    }
    if (-not (Test-Path $Python)) { throw "Python venv tidak ditemukan: $Python. Buat dulu .venv (lihat README)." }
    New-Item -ItemType Directory -Force $LogDir | Out-Null

    $res = Show-Resources
    if ($res.OnBattery) {
        Write-Warning 'Laptop tidak tercolok listrik: GPU melambat dan baterai bisa habis di tengah training.'
    }
    if ($res.FreeCommitGB -lt $MinFreeCommitGB) {
        $msg = "Sisa memori virtual {0:N1} GB (< {1} GB). Tutup aplikasi berat (browser, Claude desktop, game) " +
            "agar tidak muncul galat 'paging file is too small'."
        Write-Warning ($msg -f $res.FreeCommitGB, $MinFreeCommitGB)
    }

    $stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
    $out = Join-Path $LogDir "train_$stamp.log"
    $err = Join-Path $LogDir "train_$stamp.err.log"
    $env:PYTHONUNBUFFERED = '1'   # log langsung tertulis, tidak tertahan di buffer
    $argList = @('-m', 'floodnet_seg') + $FloodnetArgs
    $p = Start-Process -FilePath $Python -ArgumentList $argList -WorkingDirectory $Root -WindowStyle Hidden `
        -RedirectStandardOutput $out -RedirectStandardError $err -PassThru
    Set-Content -Path $PidFile -Value $p.Id -Encoding ascii

    Write-Host ''
    Write-Host "Training dimulai di latar (PID $($p.Id)): floodnet $($FloodnetArgs -join ' ')"
    Write-Host "Log      : $out"
    Write-Host "Peringatan/galat: $err"
    Write-Host 'Terminal ini boleh ditutup. Cek kemajuan: scripts\train_windows.ps1 status (atau: log)'
}

function Show-Status {
    $p = Get-TrainingProcess
    if ($p) {
        $start = $p.CreationDate
        $hours = ((Get-Date) - $start).TotalHours
        Write-Host ("Proses training: BERJALAN (PID {0}, sejak {1:yyyy-MM-dd HH:mm}, {2:N1} jam)" -f $p.ProcessId, $start, $hours)
    } else {
        Write-Host 'Proses training: tidak berjalan'
    }
    Show-Resources | Out-Null
    Write-Host ''
    & $Python -m floodnet_seg status
    $log = Get-LatestLog
    if ($log) {
        Write-Host ''
        Write-Host "--- Log terakhir: $($log.FullName) ---"
        Get-Content $log.FullName -Tail 6
        $errFile = $log.FullName -replace '\.log$', '.err.log'
        if ((Test-Path $errFile) -and (Get-Item $errFile).Length -gt 0) {
            Write-Host "--- Peringatan/galat (5 baris terakhir): $errFile ---"
            Get-Content $errFile -Tail 5
        }
    }
}

function Watch-Log {
    $log = Get-LatestLog
    if (-not $log) { Write-Host 'Belum ada log di logs\.'; return }
    Write-Host "Mengikuti $($log.FullName) (Ctrl+C untuk berhenti menonton; training tetap jalan)"
    Get-Content $log.FullName -Tail 30 -Wait
}

function Stop-Training {
    $p = Get-TrainingProcess
    if (-not $p) {
        Write-Host 'Tidak ada training yang berjalan.'
        if (Test-Path $PidFile) { Remove-Item $PidFile }
        return
    }
    # /T = seluruh pohon proses (launcher venv, interpreter, dan proses pemuat data).
    & taskkill.exe /PID $p.ProcessId /T /F | Out-Null
    Remove-Item $PidFile
    Write-Host "Training dihentikan (PID $($p.ProcessId)). Jalankan 'start' lagi untuk melanjutkan dari last.pt."
}

switch ($Action) {
    'start'  { Start-Training }
    'status' { Show-Status }
    'log'    { Watch-Log }
    'stop'   { Stop-Training }
}
