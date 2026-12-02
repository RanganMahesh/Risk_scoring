Set-Location -LiteralPath $PSScriptRoot
uv sync
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
uv run python main.py @args
