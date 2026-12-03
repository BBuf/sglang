"""Audit a warmed SGLang worker with eight real requests and a prompt-length miss."""
import argparse
import ast
from collections import defaultdict
import json
from pathlib import Path

from reproduce import check_png, generate

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('events', type=Path)
    parser.add_argument('--port', type=int, default=14031)
    args = parser.parse_args()
    contract = json.loads(Path(__file__).with_name('workload.json').read_text())
    widths = {'short': 25, 'long': 124, 'alternate': 25, 'miss': 14}
    requests = {}
    for name in ('short', 'long', 'short', 'long', 'alternate', 'short', 'miss', 'short'):
        body = dict(**contract['params'], **contract['sglang'], prompt=contract['prompts'][name],
                    model=contract['model_id'], response_format='b64_json', output_format='png')
        _, _, data = generate(json.dumps(body).encode(), args.port)
        requests[json.loads(data)['id']] = (name, check_png(data, (1024, 1024)))
    graphs = {}
    calls = defaultdict(list)
    for path in args.events.glob('worker-*.jsonl'):
        for line in path.open():
            e = json.loads(line)
            if e['event'] == 'capture':
                assert e['warmup'] and e['rank'] == 0 and e['segments'] == 1 and e['breaks'] == 0
                sig = dict(ast.literal_eval(e['signature_detail']))
                assert sig['hidden_states'][1] == (1, 1024, 3072)
                graphs[e['graph']] = sig['input_ids'][1][-1]
            if e['event'] == 'runner_call' and not e['warmup']:
                calls[e['request_ids'][0]].append(e)
    for rid, (name, digest) in requests.items():
        expected = [widths[name], 11] * 50
        matched = 0
        for i, (width, e) in enumerate(zip(expected, calls[rid], strict=True)):
            assert e['rank'] == 0 and e['step'] == i // 2
            if width == 14:
                assert e['signature_miss'] and e['outcome'] == 'eager' and not e['graphs']
            else:
                assert e['outcome'] == 'replay' and not e['signature_miss']
                assert len(e['graphs']) == 1 and graphs[e['graphs'][0]] == width
                matched += 1
        print(json.dumps(dict(id=rid, prompt=name, replays=matched, fallback=100-matched, png_sha256=digest)))

if __name__ == '__main__':
    main()
