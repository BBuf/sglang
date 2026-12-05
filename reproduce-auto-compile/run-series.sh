#!/usr/bin/env bash
set -euo pipefail
: "${RESULTS_ROOT:?new result parent}" "${MAIN_SRC:?main checkout}" "${PRE_SRC:?pre-clean checkout}" "${HEAD_SRC:?final checkout}"
P=$(cd "$(dirname "$0")" && pwd)
mkdir "$RESULTS_ROOT"
i=0
for role in main main pre pre head head main pre head head pre main pre head main main head pre; do
  case "$role" in
    main) src="$MAIN_SRC"; hash=3bf0295dc495862fadf1954e1dae5b6d81735c3c;;
    pre) src="$PRE_SRC"; hash=0286299fe1690a486954932616e74e29cf4dd8c3;;
    head) src="$HEAD_SRC"; hash=715d4bb4e0da5e0af135db81b0c10dee20f80970;;
  esac
  printf -v visit '%02d-%s' "$i" "$role"
  SGLANG_SRC="$src" EXPECTED_HEAD="$hash" K6_VISIT=clock K6_EXTENTS=9,33 RUN_DIR="$RESULTS_ROOT/$visit" "$P/reproduce.sh"
  i=$((i+1))
done
