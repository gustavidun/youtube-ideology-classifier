cd youtube-ideology-classifier
set -a && source .env && set +a
source .venv/bin/activate

#install hf cli
curl -LsSf https://hf.co/cli/install.sh | bash -s
export PATH="$HOME/.local/bin:$PATH"

#login
hf auth login --token "$HF_TOKEN"