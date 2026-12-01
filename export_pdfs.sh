#!/usr/bin/env bash
# Rebuild "Team 40 – MAB.pdf" and "Team 40 – DP.pdf" from the executed notebooks.
set -euo pipefail
cd "$(dirname "$0")"
CHROME="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"
CSS='<style>@page{size:A4;margin:14mm 12mm} body{font-size:12px}
.jp-InputArea-editor pre,.highlight pre,.jp-OutputArea-output pre{white-space:pre-wrap!important;word-break:break-word;font-size:10.5px}
.jp-InputPrompt,.jp-OutputPrompt{display:none!important} img{max-width:100%}</style>'
tmp="$(mktemp -d)"

for entry in Part1_MAB:Team40_MAB:MAB Part2_DP:Team40_DP:DP; do
  IFS=: read -r dir nb tag <<< "$entry"
  jupyter nbconvert --to html "$dir/$nb.ipynb" --output "$tmp/$nb.html" > /dev/null
  python - "$tmp/$nb.html" "$CSS" <<'EOF'
import sys
path, css = sys.argv[1], sys.argv[2]
html = open(path, encoding="utf-8").read()
open(path, "w", encoding="utf-8").write(html.replace("</head>", css + "</head>", 1))
EOF
  "$CHROME" --headless=new --disable-gpu --no-pdf-header-footer \
    --print-to-pdf="$PWD/$dir/Team 40 – $tag.pdf" "file://$tmp/$nb.html"
done
rm -rf "$tmp"
