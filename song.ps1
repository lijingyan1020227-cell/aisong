<#
.SYNOPSIS
OmniSonic Zero-Dependency Windows One-Line Song CLI (No Python required).
#>
[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [string]$Prompt = "",

    [Alias("o")]
    [string]$Out = "song.wav",

    [string]$Lyrics = "",
    [string]$Lang = "",
    [string]$Vocal = "",
    [string]$Inst = "",
    [string]$Sfx = "",
    [double]$Duration = 45.0,
    [double]$Bpm = 0.0,
    [int]$Steps = 24,
    [double]$Cfg = 5.0,
    [int]$Seed = -1,
    [string]$Endpoint = "",
    [switch]$Smoke,
    [switch]$Help
)

$ErrorActionPreference = "Stop"

if ($Help -or [string]::IsNullOrWhiteSpace($Prompt)) {
    Write-Host "OmniSonic-1.2B One-Line Song CLI (Windows PowerShell, Zero Python Required)"
    Write-Host ""
    Write-Host "Usage:"
    Write-Host '  .\song "Rock female vocal, thunder & sword sfx, electric guitar + cello" -Out my_song.wav'
    Write-Host ""
    Write-Host "Options:"
    Write-Host "  -Out / -o      Output .wav file path (default: song.wav)"
    Write-Host "  -Lyrics        Optional explicit lyrics (zh/en/ja/vocalise tags)"
    Write-Host "  -Lang          zh | en | ja | vocalise | instrumental | mixed"
    Write-Host "  -Vocal         Vocal style ID (e.g. female_anime_rock, vocalise_angelic_ah)"
    Write-Host "  -Inst          Comma-separated instruments (e.g. electric_guitar,guzheng,cello)"
    Write-Host "  -Sfx           Comma-separated timed SFX (e.g. 0:00-0:06:rain,0:08:sword_unsheathe)"
    Write-Host "  -Duration      Song duration in seconds (4..180, default: 45)"
    Write-Host "  -Bpm           Optional tempo BPM (45..210)"
    Write-Host "  -Steps         Flow ODE steps (default: 24)"
    Write-Host "  -Cfg           CFG guidance scale (default: 5.0)"
    Write-Host "  -Seed          Optional integer seed"
    Write-Host "  -Endpoint      Public Cloud Run HTTPS URL (or set OMNISONIC_URL / .omnisonic_url)"
    Write-Host "  -Smoke         Allow untrained smoke-test mode (?smoke=true)"
    exit 0
}

$baseUrl = $Endpoint.Trim()
if ([string]::IsNullOrWhiteSpace($baseUrl)) {
    if (-not [string]::IsNullOrWhiteSpace($env:OMNISONIC_URL)) {
        $baseUrl = $env:OMNISONIC_URL.Trim()
    } elseif (Test-Path ".omnisonic_url") {
        $baseUrl = (Get-Content ".omnisonic_url" -Encoding UTF8 -Raw).Trim()
    }
}

if ([string]::IsNullOrWhiteSpace($baseUrl)) {
    Write-Error "Missing endpoint URL. Pass -Endpoint https://your-cloud-run-url or save it to .omnisonic_url"
    exit 1
}

$baseUrl = $baseUrl.TrimEnd("/")
if (-not [string]::IsNullOrWhiteSpace($Endpoint)) {
    [System.IO.File]::WriteAllText((Join-Path (Get-Location) ".omnisonic_url"), $baseUrl, [System.Text.UTF8Encoding]::new($false))
}

$payload = @{
    prompt    = $Prompt
    duration  = $Duration
    steps     = $Steps
    cfg_scale = $Cfg
}
if (-not [string]::IsNullOrWhiteSpace($Lyrics)) { $payload["lyrics"] = $Lyrics }
if (-not [string]::IsNullOrWhiteSpace($Lang))   { $payload["language"] = $Lang }
if (-not [string]::IsNullOrWhiteSpace($Vocal))  { $payload["vocal_style"] = $Vocal }
if (-not [string]::IsNullOrWhiteSpace($Inst))   {
    $payload["instruments"] = @($Inst.Split(",") | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne "" })
}
if (-not [string]::IsNullOrWhiteSpace($Sfx)) {
    $payload["sfx"] = @($Sfx.Split(",") | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne "" })
}
if ($Bpm -gt 0) { $payload["bpm"] = $Bpm }
if ($Seed -ge 0) { $payload["seed"] = $Seed }

$jsonText = $payload | ConvertTo-Json -Depth 4 -Compress
$utf8Bytes = [System.Text.Encoding]::UTF8.GetBytes($jsonText)
$uri = "$baseUrl/v1/generate"
if ($Smoke) { $uri = "$uri`?smoke=true" }

Write-Host "[OmniSonic] Generating -> $Out via $uri ..."
$ProgressPreference = "SilentlyContinue"
$resp = Invoke-WebRequest -UseBasicParsing -Uri $uri -Method Post -Body $utf8Bytes -ContentType "application/json; charset=utf-8" -OutFile $Out -PassThru -TimeoutSec 600
Write-Host "[OmniSonic] Done! Saved to $Out"
Write-Host "  Weights=$($resp.Headers['X-OmniSonic-Weights']) Lang=$($resp.Headers['X-OmniSonic-Parsed-Lang']) Vocal=$($resp.Headers['X-OmniSonic-Parsed-Vocal'])"
Write-Host "  Inst=$($resp.Headers['X-OmniSonic-Parsed-Inst']) SFX=$($resp.Headers['X-OmniSonic-Parsed-SFX']) Seed=$($resp.Headers['X-OmniSonic-Seed'])"
