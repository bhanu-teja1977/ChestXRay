<#
.SYNOPSIS
    Windows PowerShell 5.1 isolated strict-mode real DenseNet-121 Playwright E2E runner.

.DESCRIPTION
    Verifies the original 4-epoch CheXpert checkpoint SHA-256 before and after execution,
    starts isolated FastAPI (port 8002, MODEL_RUNTIME_MODE=strict) and Vite (port 5175)
    backed by TEST_DATABASE_URL (cxr_platform_test) and a unique temporary storage folder
    under %TEMP%, executes frontend/playwright.strict.config.ts, preserves reports/traces/
    screenshots even on failure, and terminates only the process trees started by this script.
#>

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$CallerLocation = Get-Location
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RootDir = (Resolve-Path (Join-Path $ScriptDir "..")).Path
$BackendDir = Join-Path $RootDir "backend"
$FrontendDir = Join-Path $RootDir "frontend"
$EnvFile = Join-Path $RootDir ".env"

$BackendPython = Join-Path $BackendDir ".venv\Scripts\python.exe"
$SeedScript = Join-Path $BackendDir "scripts\seed_dev.py"
$PlaywrightCmd = Join-Path $FrontendDir "node_modules\.bin\playwright.cmd"
$StrictConfigName = "playwright.strict.config.ts"

$CheckpointPath = Join-Path $BackendDir "ml\checkpoints\densenet121_full_unweighted.pt"
$ExpectedCheckpointSha256 = "49397D8EE2D6E61399F030E3865F4FF960D21EDC23099C183C5ABE30968007A8"
$SampleXrayPath = Join-Path $RootDir "datasets\CheXpert-v1.0-small\valid\patient64541\study1\view1_frontal.jpg"

$BackendPort = 8002
$FrontendPort = 5175

function Test-LocalPortInUse {
    param([Parameter(Mandatory = $true)][int]$Port)

    $listeners = [System.Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners()
    foreach ($ep in $listeners) {
        if ($ep.Port -eq $Port) {
            return $true
        }
    }
    $client = New-Object System.Net.Sockets.TcpClient
    try {
        $async = $client.BeginConnect("127.0.0.1", $Port, $null, $null)
        $connected = $async.AsyncWaitHandle.WaitOne(250, $false)
        if ($connected) {
            $client.EndConnect($async)
            return $true
        }
        return $false
    } catch {
        return $false
    } finally {
        $client.Close()
    }
}

function Stop-OwnedProcessTree {
    param([System.Diagnostics.Process]$Process)

    if ($null -eq $Process) {
        return
    }
    try {
        if ($Process.HasExited) {
            return
        }
    } catch {
        return
    }

    $procId = $Process.Id
    $taskkill = Get-Command "taskkill.exe" -ErrorAction SilentlyContinue
    if ($null -ne $taskkill) {
        & $taskkill.Source /PID $procId /T /F 2>$null | Out-Null
    }
    try {
        if (-not $Process.HasExited) {
            Stop-Process -Id $procId -Force -ErrorAction SilentlyContinue
        }
    } catch {
        # Process already exited
    }
}

function Get-DotEnvValue {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][string]$Key
    )

    if (-not (Test-Path -LiteralPath $Path)) {
        return $null
    }
    foreach ($rawLine in (Get-Content -LiteralPath $Path -Encoding UTF8)) {
        $line = $rawLine.Trim()
        if ([string]::IsNullOrWhiteSpace($line) -or $line.StartsWith("#")) {
            continue
        }
        if ($line -match ("^" + [regex]::Escape($Key) + "\s*=\s*(.*)$")) {
            $val = $Matches[1].Trim()
            if (($val.StartsWith('"') -and $val.EndsWith('"')) -or ($val.StartsWith("'") -and $val.EndsWith("'"))) {
                $val = $val.Substring(1, $val.Length - 2)
            }
            return $val
        }
    }
    return $null
}

function Show-LogTail {
    param(
        [string]$Label,
        [string]$LogPath
    )
    if ($LogPath -and (Test-Path -LiteralPath $LogPath)) {
        $content = Get-Content -LiteralPath $LogPath -Tail 40 -ErrorAction SilentlyContinue
        if ($content) {
            Write-Host "--- $Label ($LogPath) ---" -ForegroundColor Yellow
            $content | ForEach-Object { Write-Host $_ }
        }
    }
}

# Pre-flight dependency, checkpoint SHA-256, and sample X-ray verification
if (-not (Test-Path -LiteralPath $BackendPython)) {
    throw "Backend Python virtualenv not found at: $BackendPython"
}
if (-not (Test-Path -LiteralPath $SeedScript)) {
    throw "Clinician seed script not found at: $SeedScript"
}
if (-not (Test-Path -LiteralPath $PlaywrightCmd)) {
    throw "Playwright CLI not found at: $PlaywrightCmd"
}
if (-not (Test-Path -LiteralPath (Join-Path $FrontendDir $StrictConfigName))) {
    throw "Strict Playwright config not found at: $(Join-Path $FrontendDir $StrictConfigName)"
}
if (-not (Test-Path -LiteralPath $CheckpointPath)) {
    throw "Required DenseNet-121 checkpoint not found at: $CheckpointPath"
}
$preHash = (Get-FileHash -LiteralPath $CheckpointPath -Algorithm SHA256).Hash.ToUpper()
if ($preHash -ne $ExpectedCheckpointSha256) {
    throw "Pre-flight checkpoint SHA-256 mismatch! Expected=$ExpectedCheckpointSha256 Actual=$preHash"
}
Write-Host "Pre-flight checkpoint SHA-256 verified: $preHash"

if (-not (Test-Path -LiteralPath $SampleXrayPath)) {
    throw "Required sample frontal X-ray not found at: $SampleXrayPath"
}
$npmCommand = Get-Command "npm.cmd" -ErrorAction SilentlyContinue
if ($null -eq $npmCommand) {
    throw "npm.cmd was not found on PATH."
}

# Resolve and strictly validate isolated test database URL without modifying .env
$testDbUrl = $env:TEST_DATABASE_URL
if ([string]::IsNullOrWhiteSpace($testDbUrl)) {
    $testDbUrl = Get-DotEnvValue -Path $EnvFile -Key "TEST_DATABASE_URL"
}
if ([string]::IsNullOrWhiteSpace($testDbUrl) -or ($testDbUrl -notmatch "cxr_platform_test")) {
    throw "Refusing to run strict E2E tests: TEST_DATABASE_URL must target isolated 'cxr_platform_test'."
}

# Port conflict checks before launching
if (Test-LocalPortInUse -Port $BackendPort) {
    throw "Port $BackendPort is already in use on 127.0.0.1. Stop the conflicting service first."
}
if (Test-LocalPortInUse -Port $FrontendPort) {
    throw "Port $FrontendPort is already in use on 127.0.0.1. Stop the conflicting service first."
}

# Unique temporary storage & log workspace under %TEMP%
$tempBase = [System.IO.Path]::GetTempPath()
$tmpE2eDir = Join-Path $tempBase ("cxr_e2e_strict_" + [guid]::NewGuid().ToString("N"))
$tmpStorageDir = Join-Path $tmpE2eDir "storage"
New-Item -ItemType Directory -Force -Path $tmpStorageDir | Out-Null

$backendOutLog = Join-Path $tmpE2eDir "backend_strict.out.log"
$backendErrLog = Join-Path $tmpE2eDir "backend_strict.err.log"
$frontendOutLog = Join-Path $tmpE2eDir "frontend_strict.out.log"
$frontendErrLog = Join-Path $tmpE2eDir "frontend_strict.err.log"
$preservedResultsDir = Join-Path $FrontendDir "test-results-strict"

$envKeysToManage = @(
    "DATABASE_URL",
    "STORAGE_ROOT",
    "MODEL_RUNTIME_MODE",
    "MODEL_CHECKPOINT_PATH",
    "SWIN_CHECKPOINT_PATH",
    "MODEL_DEVICE",
    "CORS_ORIGINS",
    "INFERENCE_EXECUTION_MODE",
    "E2E_USER_EMAIL",
    "E2E_USER_PASSWORD",
    "E2E_API_BASE_URL",
    "E2E_BASE_URL",
    "SEED_USER_EMAIL",
    "SEED_USER_PASSWORD",
    "SEED_USER_FULL_NAME",
    "SEED_USER_ROLE",
    "VITE_API_BASE_URL"
)
$savedEnv = @{}
foreach ($key in $envKeysToManage) {
    if (Test-Path ("Env:" + $key)) {
        $savedEnv[$key] = (Get-Item ("Env:" + $key)).Value
    } else {
        $savedEnv[$key] = $null
    }
}

$backendProc = $null
$frontendProc = $null
$exitCode = 1

try {
    $ephemeralPassword = & $BackendPython -c "import secrets; print(secrets.token_urlsafe(18))"
    if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($ephemeralPassword)) {
        throw "Failed to generate ephemeral strict E2E clinician password."
    }
    $ephemeralPassword = $ephemeralPassword.Trim()

    $env:DATABASE_URL = $testDbUrl
    $env:STORAGE_ROOT = $tmpStorageDir
    $env:MODEL_RUNTIME_MODE = "strict"
    $env:MODEL_CHECKPOINT_PATH = $CheckpointPath
    $env:SWIN_CHECKPOINT_PATH = (Join-Path $tmpE2eDir "nonexistent_swin.pt")
    $env:MODEL_DEVICE = "auto"
    $env:CORS_ORIGINS = "http://127.0.0.1:$FrontendPort,http://localhost:$FrontendPort"
    $env:INFERENCE_EXECUTION_MODE = "inprocess"

    $env:E2E_USER_EMAIL = "e2e.strict.clinician@example.org"
    $env:E2E_USER_PASSWORD = $ephemeralPassword
    $env:E2E_API_BASE_URL = "http://127.0.0.1:$BackendPort"
    $env:E2E_BASE_URL = "http://127.0.0.1:$FrontendPort"

    Write-Host "Resetting isolated E2E test schema in cxr_platform_test..."
    $schemaResetPy = "import os, sys; from pathlib import Path; from sqlalchemy import create_engine; sys.path.insert(0, str(Path.cwd().resolve())); from app.db.base import Base; from app.db import models; db_url = os.environ['DATABASE_URL']; assert 'cxr_platform_test' in db_url; e = create_engine(db_url); Base.metadata.drop_all(bind=e); Base.metadata.create_all(bind=e); e.dispose()"
    Set-Location -LiteralPath $BackendDir
    & $BackendPython -c $schemaResetPy
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to reset isolated cxr_platform_test schema."
    }

    Write-Host "Provisioning ephemeral strict E2E clinician account..."
    $env:SEED_USER_EMAIL = $env:E2E_USER_EMAIL
    $env:SEED_USER_PASSWORD = $env:E2E_USER_PASSWORD
    $env:SEED_USER_FULL_NAME = "Dr. E2E Strict Auditor"
    $env:SEED_USER_ROLE = "HEALTHCARE_PROFESSIONAL"
    & $BackendPython $SeedScript
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to seed ephemeral strict E2E clinician account."
    }

    Write-Host "Starting isolated strict FastAPI backend on http://127.0.0.1:$BackendPort..."
    $backendProc = Start-Process `
        -FilePath $BackendPython `
        -ArgumentList @("-u", "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "$BackendPort", "--log-level", "info") `
        -WorkingDirectory $BackendDir `
        -RedirectStandardOutput $backendOutLog `
        -RedirectStandardError $backendErrLog `
        -PassThru `
        -WindowStyle Hidden

    $backendReady = $false
    for ($i = 0; $i -lt 120; $i++) {
        if ($backendProc.HasExited) {
            Show-LogTail -Label "Strict Backend stderr" -LogPath $backendErrLog
            Show-LogTail -Label "Strict Backend stdout" -LogPath $backendOutLog
            throw "Strict E2E backend process exited early with code $($backendProc.ExitCode)."
        }
        try {
            $health = Invoke-RestMethod -Uri "http://127.0.0.1:$BackendPort/api/v1/health" -TimeoutSec 5
            if ($health.status -eq "ok" -and $health.model_runtime_mode -eq "strict" -and $health.inference_available -eq $true -and $health.is_trained_model -eq $true) {
                $backendReady = $true
                Write-Host ("Strict backend ready: " + ($health | ConvertTo-Json -Compress))
                break
            }
        } catch {
            # Wait for PyTorch/FastAPI startup
        }
        Start-Sleep -Milliseconds 500
    }
    if (-not $backendReady) {
        Show-LogTail -Label "Strict Backend stderr" -LogPath $backendErrLog
        Show-LogTail -Label "Strict Backend stdout" -LogPath $backendOutLog
        throw "Timed out waiting for strict E2E backend readiness at http://127.0.0.1:$BackendPort/api/v1/health."
    }

    Write-Host "Starting isolated Vite frontend on http://127.0.0.1:$FrontendPort..."
    Set-Location -LiteralPath $FrontendDir
    $env:VITE_API_BASE_URL = "http://127.0.0.1:$BackendPort"
    $frontendProc = Start-Process `
        -FilePath "cmd.exe" `
        -ArgumentList @("/c", "npm.cmd run dev -- --host 127.0.0.1 --port $FrontendPort --strictPort") `
        -WorkingDirectory $FrontendDir `
        -RedirectStandardOutput $frontendOutLog `
        -RedirectStandardError $frontendErrLog `
        -PassThru `
        -WindowStyle Hidden

    $frontendReady = $false
    for ($i = 0; $i -lt 60; $i++) {
        if ($frontendProc.HasExited) {
            Show-LogTail -Label "Strict Frontend stderr" -LogPath $frontendErrLog
            Show-LogTail -Label "Strict Frontend stdout" -LogPath $frontendOutLog
            throw "Strict E2E frontend process exited early with code $($frontendProc.ExitCode)."
        }
        try {
            $resp = Invoke-WebRequest -Uri "http://127.0.0.1:$FrontendPort/login" -UseBasicParsing -TimeoutSec 2
            if ($resp.StatusCode -eq 200) {
                $frontendReady = $true
                Write-Host "Strict frontend ready at http://127.0.0.1:$FrontendPort/login"
                break
            }
        } catch {
            # Wait for Vite dev server startup
        }
        Start-Sleep -Milliseconds 500
    }
    if (-not $frontendReady) {
        Show-LogTail -Label "Strict Frontend stderr" -LogPath $frontendErrLog
        Show-LogTail -Label "Strict Frontend stdout" -LogPath $frontendOutLog
        throw "Timed out waiting for strict E2E frontend readiness at http://127.0.0.1:$FrontendPort/login."
    }

    Write-Host "Running strict real-model Playwright E2E suite..."
    & $PlaywrightCmd test --config $StrictConfigName @args
    $exitCode = [int]$LASTEXITCODE
} finally {
    Stop-OwnedProcessTree -Process $frontendProc
    Stop-OwnedProcessTree -Process $backendProc

    # Brief pause to release Windows file handles before copying logs and removing %TEMP% storage
    Start-Sleep -Milliseconds 300
    New-Item -ItemType Directory -Force -Path $preservedResultsDir | Out-Null
    foreach ($logFile in @($backendOutLog, $backendErrLog, $frontendOutLog, $frontendErrLog)) {
        if (Test-Path -LiteralPath $logFile) {
            Copy-Item -LiteralPath $logFile -Destination (Join-Path $preservedResultsDir (Split-Path -Leaf $logFile)) -Force -ErrorAction SilentlyContinue
        }
    }

    if (Test-Path -LiteralPath $tmpE2eDir) {
        Remove-Item -LiteralPath $tmpE2eDir -Recurse -Force -ErrorAction SilentlyContinue
    }

    foreach ($key in $envKeysToManage) {
        $prev = $savedEnv[$key]
        if ($null -eq $prev) {
            Remove-Item ("Env:" + $key) -ErrorAction SilentlyContinue
        } else {
            Set-Item ("Env:" + $key) -Value $prev
        }
    }

    Set-Location -LiteralPath $CallerLocation
}

$postHash = (Get-FileHash -LiteralPath $CheckpointPath -Algorithm SHA256).Hash.ToUpper()
if ($postHash -ne $ExpectedCheckpointSha256) {
    Write-Error "Post-run checkpoint SHA-256 mismatch! Expected=$ExpectedCheckpointSha256 Actual=$postHash"
    exit 1
}
Write-Host "Post-run checkpoint SHA-256 verified unchanged: $postHash"

exit $exitCode
