#!/usr/bin/env bash
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
label=${1:?unique fresh service label}
[[ $label =~ ^[a-zA-Z0-9_-]+$ ]]
root=${RAM_DIR:-/dev/shm}/klein-mixed-"$label"
mkdir "$root"
endpoint="http://127.0.0.1:${PORT:-19938}"
curl --silent --show-error --fail "$endpoint/health" >/dev/null
for visit in qualification timing;do
 n=8;if [[ $visit == timing ]];then n=16;fi
 taskset -c "${CPU_MASK:-60-71}" python "$D/client.py" --model klein --label "$label" --endpoint "$endpoint" --visits "$n" --out "$root/$visit" --scratch "$root/write"
done
python - "$root" <<'PYRESULT'
from pathlib import Path
import json,statistics,sys
p=Path(sys.argv[1]);rs=[json.loads(l) for l in (p/'timing/requests.jsonl').read_text().splitlines()];assert len(rs)==16 and all(v['status']=='returned' and v['http']==200 for v in rs)
print(json.dumps(dict(eight_request_cycle_ms=[sum(v['e2e_ms'] for v in rs[i:i+8]) for i in (0,8)],request_p50_ms=statistics.median(v['e2e_ms'] for v in rs),result_dir=str(p)),indent=2))
PYRESULT
