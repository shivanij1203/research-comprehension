#!/usr/bin/env bash
# Assemble the files the hosted app needs into build/space. The source PDFs, .env,
# tests and scripts stay out: the app answers from the extracted facts, the index
# and the cache of saved answers, never from the PDFs themselves.
set -euo pipefail
cd "$(dirname "$0")/.."
out=build/space
rm -rf "$out" && mkdir -p "$out/data" "$out/deploy"
cp -R app docqa leaderboard src "$out/"
cp data/facts.db data/citation_graph.gpickle data/eval_with_outputs.json "$out/data/"
cp -R data/faiss "$out/data/"
mkdir -p "$out/cache" && rsync -a --exclude "_questions.jsonl" cache/ "$out/cache/"
cp deploy/Dockerfile "$out/Dockerfile"
cp deploy/requirements-space.txt "$out/deploy/"
cp deploy/space-README.md "$out/README.md"
find "$out" -name "__pycache__" -type d -prune -exec rm -rf {} +
if find "$out" -name ".env*" -o -name "*.pdf" | grep -q .; then
  echo "refusing: a .env or PDF ended up in the bundle" >&2; exit 1
fi
echo "built $out ($(du -sh "$out" | cut -f1))"
