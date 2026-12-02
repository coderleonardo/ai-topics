#!/usr/bin/env bash
# Render every ```mermaid block in the repository's Markdown files with mermaid-cli.
# Exits non-zero if any diagram fails to parse. Requires Node.js (npx).
#   tools/check_diagrams.sh            # check all
#   KEEP_SVG=1 tools/check_diagrams.sh # keep rendered SVGs in .diagrams/
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$(mktemp -d)"
OUT="${KEEP_SVG:+$ROOT/.diagrams}"; OUT="${OUT:-$WORK/svg}"
mkdir -p "$WORK/mmd" "$OUT"
echo '{"args":["--no-sandbox"]}' > "$WORK/puppeteer.json"

python3 - "$ROOT" "$WORK/mmd" <<'EOF'
import pathlib, re, sys
root, dst = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
n = 0
for md in sorted(root.rglob("*.md")):
    if any(p in md.parts for p in (".venv", "node_modules", ".diagrams")):
        continue
    for i, m in enumerate(re.finditer(r"```mermaid\n(.*?)```", md.read_text(), re.S)):
        rel = str(md.relative_to(root)).replace("/", "__")
        (dst / f"{rel}__{i}.mmd").write_text(m.group(1))
        n += 1
print(f"{n} diagrams found")
EOF

fail=0
for f in "$WORK"/mmd/*.mmd; do
  name="$(basename "$f" .mmd)"
  if ! npx -y @mermaid-js/mermaid-cli@11.4.2 -p "$WORK/puppeteer.json" -q -i "$f" -o "$OUT/$name.svg" >"$WORK/log" 2>&1; then
    fail=$((fail + 1))
    echo "FAIL ${name//__//}"; grep -m3 -iE "error|expect" "$WORK/log" | sed 's/^/   /'
  fi
done
echo "failures: $fail"
rm -rf "$WORK"
exit "$fail"
