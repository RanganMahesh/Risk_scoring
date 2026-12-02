Set-Location -LiteralPath $PSScriptRoot
uv sync
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
uv run streamlit run app.py --server.address 127.0.0.1 @args
