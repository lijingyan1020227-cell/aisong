$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force logs | Out-Null
Write-Host "[OmniSonic] Starting continuous RTX 5060 training -> logs\train_5060.log"
& ".\.venv\Scripts\python.exe" -u "scripts\continuous_train_5060.py" *>> "logs\train_5060.log"
