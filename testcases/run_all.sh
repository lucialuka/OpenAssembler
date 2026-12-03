#!/usr/bin/env bash
# Build, verify and run the example ML repositories with OpenAssembler.
#
#   testcases/run_all.sh                       # all three, on Modal
#   testcases/run_all.sh --backend user@a100   # on your own A100 host
#   testcases/run_all.sh 02_cnn_image_classifier   # one repository
#
# Requires the `openassembler` command (Homebrew install) and, for --backend modal,
# `modal setup`. Each repository takes roughly a minute and uses an A100 for a few seconds.
set -euo pipefail
cd "$(dirname "$0")"

backend=modal
repos=()
while [ $# -gt 0 ]; do
  case "$1" in
    --backend) backend="$2"; shift 2 ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) repos+=("${1%/}"); shift ;;
  esac
done
[ ${#repos[@]} -gt 0 ] || repos=(01_tabular_residual_regressor 02_cnn_image_classifier 03_tiny_causal_lm)

for repo in "${repos[@]}"; do
  echo "=== $repo: inspect"
  openassembler inspect "$repo"

  echo "=== $repo: compile + verify the model (also compile-checks every kernel)"
  openassembler compile "$repo" --backend "$backend" --verify

  echo "=== $repo: compile + verify the custom kernels on their own"
  openassembler compile "$repo" --frontend native --backend "$backend" --verify \
    --out-dir "$repo/output/kernels"

  echo "=== $repo: replay the model on the GPU and re-check it against the CPU reference"
  openassembler run "$repo" --backend "$backend" --verify-application

  for spec in "$repo"/launch/*.json; do
    echo "=== $repo: launch kernels with $spec"
    openassembler run "$repo" --out-dir "$repo/output/kernels" --spec "$spec" --backend "$backend"
  done
done
echo "all repositories passed"
