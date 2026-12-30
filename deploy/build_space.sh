#!/usr/bin/env bash
# Assemble the hosted, uploads-only version of Lemma into build/space: code only.
# The example collection (its data, pages and PDFs), the cache of saved answers,
# .env, tests and scripts all stay out.
set -euo pipefail
cd "$(dirname "$0")/.."
out=build/space
rm -rf "$out" && mkdir -p "$out/deploy"
cp -R app docqa leaderboard src "$out/"
(cd "$out/app/static" && rm -rf index.html app.js how.js map.js sample.json results.html results.js results.css vendor)
cp deploy/Dockerfile "$out/Dockerfile"
cp deploy/requirements-space.txt "$out/deploy/"
cp deploy/space-README.md "$out/README.md"
find "$out" -name "__pycache__" -type d -prune -exec rm -rf {} +
if find "$out" \( -name ".env*" -o -name "*.pdf" -o -name "*.db" -o -name "*.jsonl" -o -name "cache" -o -name "data" \) | grep -q .; then
  echo "refusing: private or example data ended up in the bundle" >&2; exit 1
fi
echo "built $out ($(du -sh "$out" | cut -f1))"
