#!/usr/bin/env bash
# Pre-release check: run the full CI matrix (including macOS and all wheels)
# on a ref by hand, wait for it, and print the commit it verified.
#
#     scripts/release_check.sh [ref]      # default: main
#
# Exits nonzero unless the run succeeded. Tag only the commit it names.
set -euo pipefail

ref=${1:-main}
sha=$(gh api "repos/{owner}/{repo}/commits/$ref" --jq .sha)
since=$(date -u +%Y-%m-%dT%H:%M:%SZ)
gh workflow run ci.yml --ref "$ref"

run=
for _ in $(seq 60); do
  run=$(gh run list --workflow ci.yml --event workflow_dispatch --branch "$ref" \
    --json databaseId,createdAt,headSha \
    --jq "[.[] | select(.createdAt >= \"$since\" and .headSha == \"$sha\")][0].databaseId // empty")
  [ -n "$run" ] && break
  sleep 5
done
if [ -z "$run" ]; then
  echo "no dispatch run of ci.yml on $ref appeared" >&2
  exit 1
fi

echo "full CI on $ref at $sha: run $run"
if gh run watch "$run" --exit-status --interval 60 >/dev/null; then
  echo "passed: tag $sha"
else
  echo "failed: see $(gh run view "$run" --json url --jq .url)" >&2
  exit 1
fi
