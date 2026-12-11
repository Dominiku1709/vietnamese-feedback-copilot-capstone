#!/usr/bin/env bash
# Download UIT-ViSFD (research use; contact the authors for commercial use) into data/raw/.
set -euo pipefail
cd "$(dirname "$0")/.."
TMP=$(mktemp -d)
git clone --depth 1 https://github.com/LuongPhan/UIT-ViSFD.git "$TMP/visfd"
mkdir -p data/raw
unzip -o -q "$TMP/visfd/UIT-ViSFD.zip" -d data/raw
rm -rf "$TMP"
wc -l data/raw/*.csv
