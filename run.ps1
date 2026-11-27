$project = $PSScriptRoot
$localPython = Join-Path $project '.venv\Scripts\python.exe'
if (Test-Path -LiteralPath $localPython) {
    $runtime = $localPython
} elseif ($env:DAQFL_PYTHON) {
    $runtime = $env:DAQFL_PYTHON
} elseif (Test-Path -LiteralPath 'C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1123-915-0_26.1123.915.0_x64__3k8sg7r9htsxt/dependencies/python/python.exe') {
    $runtime = 'C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1123-915-0_26.1123.915.0_x64__3k8sg7r9htsxt/dependencies/python/python.exe'
} else {
    $packages = Get-ChildItem -Path "$env:ProgramFiles\WindowsApps\OpenAI.CodexPrimaryRuntime.*" -Directory -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending
    $runtime = $packages | ForEach-Object { Join-Path $_.FullName 'dependencies\python\python.exe' } |
        Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
    if (-not $runtime) {
        $launcher = Get-Command py -ErrorAction SilentlyContinue
        if (-not $launcher) { throw 'Create .venv with Python 3.12 or set DAQFL_PYTHON.' }
        & $launcher.Source -3.12 (Join-Path $project 'daqfl.py') @args
        exit $LASTEXITCODE
    }
}
& $runtime (Join-Path $project 'daqfl.py') @args
exit $LASTEXITCODE
