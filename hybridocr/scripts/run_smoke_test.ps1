$ErrorActionPreference = "Stop"

$venvPython = Join-Path ".venv2" "Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    throw "未找到 .venv2\\Scripts\\python.exe，请先执行 scripts\\setup_test_env.ps1"
}

$env:PYTHONPATH = (Resolve-Path ".").Path

& $venvPython -m pytest tests -q -o addopts=
& $venvPython -c "import hybridocr.app as app_mod; print(app_mod.app.title)"

