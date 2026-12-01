cd youtube-ideology-classifier
git pull

export PATH="$HOME/.local/bin:$PATH"

make install

#load .env
set -a && source .env && set +a

#install hf cli
curl -LsSf https://hf.co/cli/install.sh | bash -s

#login
hf auth login --token "$HF_TOKEN"

#download data
hf download gustavidun/yt-ideology-classifier-data --type dataset --local-dir data
