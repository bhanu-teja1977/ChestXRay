<#
.SYNOPSIS
    Windows PowerShell 5.1 isolated Playwright E2E runner for Chest X-ray Intelligence Platform.

.DESCRIPTION
    Launches isolated ephemeral FastAPI (port 8001, integration_test mode) and Vite
    (port 5174) processes backed by TEST_DATABASE_URL (cxr_platform_test) and a unique
    temporary storage directory under %TEMP%, seeds an ephemeral clinician account, runs
    Playwright E2E tests, preserves Playwright reports/artifacts, and cleanly stops only
    the process trees started by this script.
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

$BackendPort = 8001
$FrontendPort = 5174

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

# Pre-flight dependency checks
if (-not (Test-Path -LiteralPath $BackendPython)) {
    throw "Backend Python virtualenv not found at: $BackendPython"
}
if (-not (Test-Path -LiteralPath $SeedScript)) {
    throw "Clinician seed script not found at: $SeedScript"
}
if (-not (Test-Path -LiteralPath $PlaywrightCmd)) {
    throw "Playwright CLI not found at: $PlaywrightCmd. Run 'npm install' inside frontend/."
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
if ([string]::IsNullOrWhiteSpace($testDbUrl)) {
    throw "TEST_DATABASE_URL must be configured in environment or $EnvFile."
}
if ($testDbUrl -notmatch "cxr_platform_test") {
    throw "Refusing to run E2E tests: TEST_DATABASE_URL must target isolated 'cxr_platform_test'."
}

# Port conflict checks prior to spawning ephemeral servers
if (Test-LocalPortInUse -Port $BackendPort) {
    throw "Port $BackendPort is already in use on 127.0.0.1. Stop the conflicting service before running E2E tests."
}
if (Test-LocalPortInUse -Port $FrontendPort) {
    throw "Port $FrontendPort is already in use on 127.0.0.1. Stop the conflicting service before running E2E tests."
}

# Unique temporary workspace under %TEMP% for storage, isolated non-existent checkpoints, and server logs
$tempBase = [System.IO.Path]::GetTempPath()
$tmpE2eDir = Join-Path $tempBase ("cxr_e2e_" + [guid]::NewGuid().ToString("N"))
$tmpStorageDir = Join-Path $tmpE2eDir "storage"
New-Item -ItemType Directory -Force -Path $tmpStorageDir | Out-Null

$backendOutLog = Join-Path $tmpE2eDir "backend.out.log"
$backendErrLog = Join-Path $tmpE2eDir "backend.err.log"
$frontendOutLog = Join-Path $tmpE2eDir "frontend.out.log"
$frontendErrLog = Join-Path $tmpE2eDir "frontend.err.log"

$envKeysToManage = @(
    "DATABASE_URL",
    "STORAGE_ROOT",
    "MODEL_RUNTIME_MODE",
    "MODEL_CHECKPOINT_PATH",
    "SWIN_CHECKPOINT_PATH",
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
        throw "Failed to generate ephemeral E2E clinician password."
    }
    $ephemeralPassword = $ephemeralPassword.Trim()

    $env:DATABASE_URL = $testDbUrl
    $env:STORAGE_ROOT = $tmpStorageDir
    $env:MODEL_RUNTIME_MODE = "integration_test"
    $env:MODEL_CHECKPOINT_PATH = (Join-Path $tmpE2eDir "nonexistent_densenet.pt")
    $env:SWIN_CHECKPOINT_PATH = (Join-Path $tmpE2eDir "nonexistent_swin.pt")
    $env:CORS_ORIGINS = "http://127.0.0.1:$FrontendPort,http://localhost:$FrontendPort"
    $env:INFERENCE_EXECUTION_MODE = "inprocess"

    $env:E2E_USER_EMAIL = "e2e.clinician@example.org"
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

    Write-Host "Provisioning ephemeral E2E clinician account..."
    $env:SEED_USER_EMAIL = $env:E2E_USER_EMAIL
    $env:SEED_USER_PASSWORD = $env:E2E_USER_PASSWORD
    $env:SEED_USER_FULL_NAME = "Dr. E2E Reviewer"
    $env:SEED_USER_ROLE = "HEALTHCARE_PROFESSIONAL"
    & $BackendPython $SeedScript
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to seed ephemeral E2E clinician account."
    }

    Write-Host "Starting isolated E2E FastAPI backend on http://127.0.0.1:$BackendPort (integration_test mode)..."
    $backendProc = Start-Process `
        -FilePath $BackendPython `
        -ArgumentList @("-u", "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "$BackendPort", "--log-level", "warning") `
        -WorkingDirectory $BackendDir `
        -RedirectStandardOutput $backendOutLog `
        -RedirectStandardError $backendErrLog `
        -PassThru `
        -WindowStyle Hidden

    $backendReady = $false
    for ($i = 0; $i -lt 120; $i++) {
        if ($backendProc.HasExited) {
            Show-LogTail -Label "Backend stderr" -LogPath $backendErrLog
            Show-LogTail -Label "Backend stdout" -LogPath $backendOutLog
            throw "Isolated E2E backend process exited early with code $($backendProc.ExitCode)."
        }
        try {
            $health = Invoke-RestMethod -Uri "http://127.0.0.1:$BackendPort/api/v1/health" -TimeoutSec 2
            if ($health.status -eq "ok" -and $health.model_runtime_mode -eq "integration_test" -and $health.inference_available -eq $true -and $health.is_trained_model -eq $false) {
                $backendReady = $true
                Write-Host ("Backend ready: " + ($health | ConvertTo-Json -Compress))
                break
            }
        } catch {
            # Wait for PyTorch/FastAPI startup
        }
        Start-Sleep -Milliseconds 500
    }
    if (-not $backendReady) {
        Show-LogTail -Label "Backend stderr" -LogPath $backendErrLog
        Show-LogTail -Label "Backend stdout" -LogPath $backendOutLog
        throw "Timed out waiting for isolated E2E backend readiness at http://127.0.0.1:$BackendPort/api/v1/health."
    }

    Write-Host "Starting isolated E2E Vite frontend on http://127.0.0.1:$FrontendPort..."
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
            Show-LogTail -Label "Frontend stderr" -LogPath $frontendErrLog
            Show-LogTail -Label "Frontend stdout" -LogPath $frontendOutLog
            throw "Isolated E2E frontend process exited early with code $($frontendProc.ExitCode)."
        }
        try {
            $resp = Invoke-WebRequest -Uri "http://127.0.0.1:$FrontendPort/login" -UseBasicParsing -TimeoutSec 2
            if ($resp.StatusCode -eq 200) {
                $frontendReady = $true
                Write-Host "Frontend ready at http://127.0.0.1:$FrontendPort/login"
                break
            }
        } catch {
            # Wait for Vite dev server startup
        }
        Start-Sleep -Milliseconds 500
    }
    if (-not $frontendReady) {
        Show-LogTail -Label "Frontend stderr" -LogPath $frontendErrLog
        Show-LogTail -Label "Frontend stdout" -LogPath $frontendOutLog
        throw "Timed out waiting for isolated E2E frontend readiness at http://127.0.0.1:$FrontendPort/login."
    }

    Write-Host "Running Playwright E2E suite (reports and failure artifacts preserved under frontend/)..."
    & $PlaywrightCmd test @args
    $exitCode = [int]$LASTEXITCODE
    if ($exitCode -ne 0) {
        Show-LogTail -Label "Backend stderr" -LogPath $backendErrLog
        Show-LogTail -Label "Frontend stderr" -LogPath $frontendErrLog
    }
} finally {
    Stop-OwnedProcessTree -Process $frontendProc
    Stop-OwnedProcessTree -Process $backendProc

    # Brief pause so Windows releases file locks on logs/temp storage before cleanup
    Start-Sleep -Milliseconds 300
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

exit $exitCode
