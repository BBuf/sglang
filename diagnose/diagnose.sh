#!/usr/bin/env bash
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
REPRO=${REPRO_DIR:?point to the separately provided reproduce directory}
ROLE=${1:?generation-only edit-only dual or before-cleanup}
export B200_BCG_AUDIT_DIR=${TRACE_DIR:?new diagnostic output directory}/rank
mkdir -p "$B200_BCG_AUDIT_DIR"
export PYTHONPATH="$D/rank-hooks${PYTHONPATH:+:$PYTHONPATH}"
export PROFILE_KEY=${PROFILE_KEY:?choose a temporary profiling key of your own}
# The timed server is separate. For this diagnostic only, append the ordinary administration argument.
python - "$REPRO/serve.sh" "$TRACE_DIR/serve-profile.sh" <<'PYS'
import sys,pathlib
p,q=map(pathlib.Path,sys.argv[1:]);s=p.read_text()
s=s.replace('D=$(cd "$(dirname "$0")" && pwd)', 'D="$REPRO_DIR"')
assert s.count('exec taskset -c "$mask" sglang serve')==1
q.write_text(s.replace('exec taskset -c "$mask" sglang serve','exec taskset -c "$mask" sglang serve --admin-api-key "$PROFILE_KEY"'))
PYS
exec bash "$TRACE_DIR/serve-profile.sh" "$ROLE"
