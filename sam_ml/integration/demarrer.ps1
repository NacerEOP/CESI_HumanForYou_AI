param([ValidateSet('ml','backend','demo')][string]$Service = 'backend')
$ErrorActionPreference = 'Stop'
$kitRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$kitPython = Join-Path $kitRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $kitPython)) {
    throw 'Créer le venv du kit et installer requirements.txt ; voir docs/DEMARRAGE_NACER.md.'
}
Push-Location -LiteralPath $kitRoot
try {
    switch ($Service) {
        'ml' { & $kitPython -m runtime.server }
        'backend' { & $kitPython -m integration.backend }
        'demo' { & $kitPython -m http.server 5173 --bind 127.0.0.1 --directory frontend }
    }
    if ($LASTEXITCODE -ne 0) { throw "Le service $Service s'est arrêté avec une erreur." }
} finally { Pop-Location }
