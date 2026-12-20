#!/bin/bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"

python -m venv "$ROOT/.venv"
. "$ROOT/.venv/bin/activate"
python -m pip install --upgrade pip
python -m pip install -r "$ROOT/requirements.txt"

python - <<'PY'
import nltk
for pkg in ("punkt", "punkt_tab", "wordnet", "omw-1.4"):
    nltk.download(pkg)
PY

echo
echo "Models are pulled on first use into \$HF_HOME:"
echo "  mistralai/Mistral-7B-Instruct-v0.1, mistralai/Mistral-7B-Instruct-v0.3"
echo "  meta-llama/Meta-Llama-3-8B-Instruct, meta-llama/Llama-3.1-8B-Instruct"
echo "  Qwen/Qwen-7B-Chat, Qwen/Qwen2-7B-Instruct, Qwen/Qwen3-4B-Instruct-2507"
echo "  allenai/led-base-16384"
echo "  bespokelabs/Bespoke-MiniCheck-7B, lytang/MiniCheck-Flan-T5-Large"
echo "  microsoft/deberta-large-mnli, nvidia/NV-Embed-v2, roberta-large"
echo
echo "Export SCIZOOM_ROOT, then run scripts/reproduce.sh <section>|all"
