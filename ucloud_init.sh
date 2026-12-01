cd youtube-ideology-classifier
git pull
source .venv/bin/activate

#load .env
set -a && source .env && set +a

#install hf cli
curl -LsSf https://hf.co/cli/install.sh | bash -s
export PATH="$HOME/.local/bin:$PATH"

#login
hf auth login --token "$HF_TOKEN"

#download data
hf download gustavidun/yt_ideology_classifier_data --type dataset --local-dir data
