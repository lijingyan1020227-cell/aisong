$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force logs | Out-Null

Get-Process cloudflared -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Get-Process ssh -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Get-NetTCPConnection -LocalPort 8080 -State Listen -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }
Start-Sleep -Seconds 1

$env:OMNISONIC_CONFIG = "configs/rtx5060_180m.yaml"
$env:OMNISONIC_CKPT_DIR = "checkpoints/production"

$apiProc = Start-Process -FilePath "$PWD\.venv\Scripts\python.exe" `
    -ArgumentList "-m", "uvicorn", "omnisonic.serve.app:app", "--host", "127.0.0.1", "--port", "8080" `
    -RedirectStandardOutput "$PWD\logs\uvicorn.log" `
    -RedirectStandardError "$PWD\logs\uvicorn_err.log" `
    -PassThru

$apiReady = $false
for ($i = 0; $i -lt 25; $i++) {
    Start-Sleep -Seconds 1
    try {
        $resp = Invoke-WebRequest -Uri "http://127.0.0.1:8080/health" -UseBasicParsing -TimeoutSec 2
        if ($resp.StatusCode -eq 200) {
            $apiReady = $true
            break
        }
    } catch { }
}
if (-not $apiReady) {
    Write-Error "Uvicorn failed to become healthy on 127.0.0.1:8080 within 25s. Check logs\uvicorn_err.log"
    exit 1
}

function Test-TunnelHealth([string]$Url) {
    try {
        Clear-DnsClientCache -ErrorAction SilentlyContinue
        $r = Invoke-WebRequest -Uri "$Url/health" -UseBasicParsing -TimeoutSec 5
        return ($r.StatusCode -eq 200)
    } catch {
        return $false
    }
}

$publicUrl = ""
$tunProc = $null
$tunMode = ""

# 1. Try Cloudflare Quick Tunnel first and verify external DNS/HTTPS reachability
Remove-Item "$PWD\logs\cloudflared.log" -ErrorAction SilentlyContinue
$cfProc = Start-Process -FilePath "$PWD\bin\cloudflared.exe" `
    -ArgumentList "tunnel", "--url", "http://127.0.0.1:8080", "--protocol", "http2", "--edge-ip-version", "4", "--logfile", "$PWD\logs\cloudflared.log", "--no-autoupdate" `
    -PassThru

$cfUrl = ""
for ($i = 0; $i -lt 20; $i++) {
    Start-Sleep -Seconds 1
    if (Test-Path "$PWD\logs\cloudflared.log") {
        $txt = Get-Content "$PWD\logs\cloudflared.log" -Raw -ErrorAction SilentlyContinue
        if ($txt -match "(https://[a-z0-9-]+\.trycloudflare\.com)") {
            $cfUrl = $matches[1]
            break
        }
    }
}

if (-not [string]::IsNullOrWhiteSpace($cfUrl)) {
    for ($p = 0; $p -lt 2; $p++) {
        Start-Sleep -Seconds 2
        if (Test-TunnelHealth $cfUrl) {
            $publicUrl = $cfUrl
            $tunProc = $cfProc
            $tunMode = "cloudflare"
            break
        }
    }
}

# 2. Automatic zero-auth HTTPS fallback via built-in OpenSSH (localhost.run) if trycloudflare DNS is unreachable
if ([string]::IsNullOrWhiteSpace($publicUrl)) {
    Write-Host "[OmniSonic] trycloudflare DNS unavailable, switching to localhost.run HTTPS tunnel..."
    if ($cfProc -and -not $cfProc.HasExited) {
        Stop-Process -Id $cfProc.Id -Force -ErrorAction SilentlyContinue
    }
    Remove-Item "$PWD\logs\lhr.log", "$PWD\logs\lhr_err.log" -ErrorAction SilentlyContinue
    $tunProc = Start-Process -FilePath "ssh.exe" `
        -ArgumentList "-T", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=NUL", "-o", "ServerAliveInterval=30", "-o", "ExitOnForwardFailure=yes", "-R", "80:127.0.0.1:8080", "nokey@localhost.run" `
        -RedirectStandardOutput "$PWD\logs\lhr.log" `
        -RedirectStandardError "$PWD\logs\lhr_err.log" `
        -PassThru
    $tunMode = "lhr"

    for ($i = 0; $i -lt 25; $i++) {
        Start-Sleep -Seconds 1
        if (Test-Path "$PWD\logs\lhr.log") {
            $ltxt = Get-Content "$PWD\logs\lhr.log" -Raw -ErrorAction SilentlyContinue
            if (-not [string]::IsNullOrWhiteSpace($ltxt)) {
                $lmatches = [regex]::Matches($ltxt, "(https://[a-z0-9.-]+\.lhr\.life)")
                if ($lmatches.Count -gt 0) {
                    $cand = $lmatches[$lmatches.Count - 1].Value
                    if (Test-TunnelHealth $cand) {
                        $publicUrl = $cand
                        break
                    }
                }
            }
        }
    }
}

if ([string]::IsNullOrWhiteSpace($publicUrl)) {
    Write-Error "Failed to establish reachable HTTPS tunnel via Cloudflare or localhost.run. Check logs\"
    exit 1
}

[System.IO.File]::WriteAllText((Join-Path $PWD ".omnisonic_url"), $publicUrl, [System.Text.UTF8Encoding]::new($false))
Write-Host "[OmniSonic] Public HTTPS API Live ($tunMode): $publicUrl (saved to .omnisonic_url)"
Write-Host "[OmniSonic] Test one-liner: .\song `"Rock female vocal, thunder & sword sfx`" -o test.wav"

while (-not $apiProc.HasExited -and -not $tunProc.HasExited) {
    Start-Sleep -Seconds 5
    if ($tunMode -eq "lhr" -and (Test-Path "$PWD\logs\lhr.log")) {
        $ltxt = Get-Content "$PWD\logs\lhr.log" -Raw -ErrorAction SilentlyContinue
        if (-not [string]::IsNullOrWhiteSpace($ltxt)) {
            $lmatches = [regex]::Matches($ltxt, "(https://[a-z0-9.-]+\.lhr\.life)")
            if ($lmatches.Count -gt 0) {
                $latestUrl = $lmatches[$lmatches.Count - 1].Value
                if ($latestUrl -ne $publicUrl) {
                    $publicUrl = $latestUrl
                    [System.IO.File]::WriteAllText((Join-Path $PWD ".omnisonic_url"), $publicUrl, [System.Text.UTF8Encoding]::new($false))
                    Write-Host "[OmniSonic] Rotated Public HTTPS API URL: $publicUrl"
                }
            }
        }
    }
}
