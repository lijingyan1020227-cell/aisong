$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force logs | Out-Null

$env:OMNISONIC_CONFIG = "configs/rtx5060_180m.yaml"
$env:OMNISONIC_CKPT_DIR = "checkpoints/production"

$apiProc = Start-Process -FilePath "$PWD\.venv\Scripts\python.exe" `
    -ArgumentList "-m", "uvicorn", "omnisonic.serve.app:app", "--host", "127.0.0.1", "--port", "8080" `
    -RedirectStandardOutput "$PWD\logs\uvicorn.log" `
    -RedirectStandardError "$PWD\logs\uvicorn_err.log" `
    -PassThru

Start-Sleep -Seconds 3
Remove-Item "$PWD\logs\cloudflared.log" -ErrorAction SilentlyContinue
$cfProc = Start-Process -FilePath "$PWD\bin\cloudflared.exe" `
    -ArgumentList "tunnel", "--url", "http://127.0.0.1:8080", "--logfile", "$PWD\logs\cloudflared.log", "--no-autoupdate" `
    -PassThru

$publicUrl = ""
for ($i = 0; $i -lt 30; $i++) {
    Start-Sleep -Seconds 1
    if (Test-Path "$PWD\logs\cloudflared.log") {
        $txt = Get-Content "$PWD\logs\cloudflared.log" -Raw -ErrorAction SilentlyContinue
        if ($txt -match "(https://[a-z0-9-]+\.trycloudflare\.com)") {
            $publicUrl = $matches[1]
            break
        }
    }
}

if ([string]::IsNullOrWhiteSpace($publicUrl)) {
    Write-Error "Timed out waiting for Cloudflare Quick Tunnel URL. Check logs\cloudflared.log"
    exit 1
}

[System.IO.File]::WriteAllText((Join-Path $PWD ".omnisonic_url"), $publicUrl, [System.Text.UTF8Encoding]::new($false))
Write-Host "[OmniSonic] Public HTTPS API Live: $publicUrl (saved to .omnisonic_url)"
Write-Host "[OmniSonic] Test one-liner: .\song `"Rock female vocal, thunder & sword sfx`" -o test.wav"
Wait-Process -Id $apiProc.Id, $cfProc.Id
