cd youtube-ideology-classifier
git pull

export PATH="$HOME/.local/bin:$PATH"

#ensure uv + .venv
if [ "$(uname -s)" = "Linux" ]; then
  VLLM_PY=$(awk 'NR==1{sub(/^#!/,""); print $1}' .venv/bin/vllm 2>/dev/null || true)
  if ! .venv/bin/python -c "" >/dev/null 2>&1 || [ -z "$VLLM_PY" ] || [ ! -x "$VLLM_PY" ]; then
    make venv
  else
    make install
  fi
else
  make install
fi

#load .env
set -a && source .env && set +a

#install hf cli
command -v hf >/dev/null 2>&1 || curl -LsSf https://hf.co/cli/install.sh | bash -s

#login
hf auth login --token "$HF_TOKEN"

#download data
hf download gustavidun/yt-ideology-classifier-data --type dataset --local-dir data
