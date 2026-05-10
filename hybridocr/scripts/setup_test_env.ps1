param(
    [string]$PythonPath = "py",
    [string]$VenvPath = ".venv2"
)

$ErrorActionPreference = "Stop"

function Resolve-Python {
    param([string]$RequestedPath)

    if ($RequestedPath -eq "py") {
        try {
            & py --version | Out-Null
            return "py"
        } catch {
        }
    }

    if (Test-Path $RequestedPath) {
        return $RequestedPath
    }

    $fallback = "C:\Users\Administrator\.pyenv\pyenv-win\versions\3.12.9\python.exe"
    if (Test-Path $fallback) {
        return $fallback
    }

    throw "未找到可用 Python 解释器。"
}

$resolvedPython = Resolve-Python -RequestedPath $PythonPath

if ($resolvedPython -eq "py") {
    & py -m venv $VenvPath
} else {
    & $resolvedPython -m venv $VenvPath
}

$venvPython = Join-Path $VenvPath "Scripts\python.exe"

$tmpDir = Join-Path (Resolve-Path ".") ".tmp"
New-Item -ItemType Directory -Force -Path $tmpDir | Out-Null
$env:TMP = $tmpDir
$env:TEMP = $tmpDir

try {
    & $venvPython -m ensurepip --upgrade
} catch {
    Write-Warning "ensurepip 执行失败，请检查当前环境权限或改用可联网安装。"
}

& $venvPython -m pip install -r "requirements-test-minimal.txt"

