#!/bin/sh
set -eu
cd "$(dirname "$0")/.."

if [ "$(uname -s)" != Darwin ] || [ "$(uname -m)" != arm64 ]; then
  echo "This setup script packages the local runner for Apple Silicon macOS." >&2
  exit 1
fi

mkdir -p .local/models .local/runner .local/tmp
export TMPDIR="$PWD/.local/tmp"
export PIP_CACHE_DIR="$PWD/.local/pip"
export XDG_CACHE_HOME="$PWD/.local/cache"

check_file() {
  printf '%s  %s\n' "$1" "$2" | LC_ALL=C shasum -a 256 -c -
}

fetch() {
  url=$1
  file=$2
  digest=$3
  maximum=$4
  if [ -f "$file" ]; then
    check_file "$digest" "$file"
    return
  fi
  attempts=0
  until curl --fail --silent --show-error --location --continue-at - \
      --connect-timeout 15 --max-filesize "$maximum" "$url" --output "$file.part"; do
    attempts=$((attempts + 1))
    if [ "$attempts" -ge 8 ]; then
      echo "Download stopped for $file. Run setup again to resume." >&2
      return 1
    fi
    sleep 2
  done
  check_file "$digest" "$file.part"
  mv "$file.part" "$file"
}

python3 -m venv .venv
.venv/bin/python -m pip install --disable-pip-version-check -r requirements.txt

e5="https://huggingface.co/Xenova/multilingual-e5-small/resolve/47e7f55"
fetch "$e5/onnx/model_quantized.onnx?download=true" .local/models/e5.onnx \
  f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193 120000000
fetch "$e5/tokenizer.json?download=true" .local/models/tokenizer.json \
  0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39 18000000
fetch "https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/resolve/61cf2fa/Qwen3-1.7B-Q8_0.gguf?download=true" \
  .local/models/qwen.gguf 061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a 1860000000
fetch "https://github.com/ggml-org/llama.cpp/releases/download/b13171/llama-b13171-bin-macos-arm64.tar.gz" \
  .local/runner/llama.tar.gz 2aabc6be47f7287c30c734c6af2118a765b8e1db17bde84af3a34c134561d84b 18000000

tar -xzf .local/runner/llama.tar.gz -C .local/runner --strip-components 1
.local/runner/llama-server --version
