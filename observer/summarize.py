"""Cross-check complete real request/rank coverage against an independent call ledger."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


def verify(directory, expected):
    source_files = sorted(directory.glob("events-*.jsonl"))
    errors = [] if source_files else ["no event files"]
    actual = defaultdict(list)
    records = {}
    signatures = {}
    probes_by_graph = {}
    totals = Counter()
    for path in source_files:
        begins, regions, accepted = {}, {}, {}
        for line in path.read_text().splitlines():
            row = json.loads(line)
            ev = row["event"]
            totals[ev] += 1
            if ev == "signature":
                signatures[row["signature"]] = row["fields"]
                continue
            if ev == "capture_region_begin":
                begins[row["graph"]] = row
            if ev == "capture_region_end" and row["ok"]:
                begin = begins.get(row["graph"], {})
                if begin.get("capture_call") == row["capture_call"]:
                    regions[row["graph"]] = row
            if ev == "capture_admitted":
                graph = row["graph"]
                region = regions.get(graph, {})
                if (row.get("warmup") is True and region.get("capture_call") == row["capture_call"]
                        and region.get("segments") == row["segments"] and row["segments"] > 0):
                    accepted[graph] = row
                    probes_by_graph[(row["pid"],graph)] = region.get("_probe_counts", {})
            # A region opened for a real request is an unexpected attempt, even on failure.
            if ev == "capture_region_begin" and row.get("warmup") is False:
                errors.append(f"{path.name} actual capture while serving {row.get('ids')}")
            if row.get("warmup") or "rank" not in row:
                continue
            ids = row.get("forward_ids") or row.get("ids", [])
            if ev in {"dit_call", "dit_return", "dit_bypass", "eager_fallback", "graph_replayed"} and not ids:
                errors.append(f"{path.name} uncorrelated {ev} at {row['time_ns']}")
            if ev == "graph_replayed":
                match = accepted.get(row["graph"])
                row["warmup_graph_ok"] = bool(match and match["signature"] == row["signature"]
                                              and match["model"] == row["model"]
                                              and match["rank"] == row["rank"])
            if ev == "runner_reset":
                for graph in row["graphs"]:
                    accepted.pop(graph, None)
            for rid in ids:
                actual[(rid, str(row.get("rank")))].append(row)
    for req in expected.get("requests", []):
        rid = req["id"]
        for rank, models in req["ranks"].items():
            rows = actual[(rid, rank)]
            boundary = [x for x in rows if x["event"] == "request_end" and not x["error"]]
            if not boundary:
                errors.append(f"{rid} rank {rank} missing successful worker request boundary")
            model_summary = {}
            for model, expected_count in models.items():
                relevant = [x for x in rows if x.get("model") == model]
                calls = [x for x in relevant if x["event"] == "dit_call"]
                returns = [x for x in relevant if x["event"] == "dit_return"]
                graphs = [x for x in relevant if x["event"] == "graph_replayed"]
                failures = [x for x in relevant if x["event"] in {"eager_fallback", "dit_bypass", "dit_error"}]
                counts = Counter(x["event"] for x in relevant)
                model_summary[model] = {"events": dict(counts),
                    "signatures": sorted({x["signature"] for x in calls}),
                    "graphs": sorted({(x["pid"],x["graph"]) for x in graphs}),
                    "segments": sum(x["segments"] for x in graphs),
                    "reasons": dict(Counter(x.get("reason", x["event"]) for x in failures))}
                positive = isinstance(expected_count, int) and expected_count > 0
                ids = lambda seq: Counter((x["pid"],x["call"]) for x in seq)
                if not (positive and len(calls) == expected_count and ids(calls) == ids(returns)
                        and ids(calls) == ids(graphs) and not failures):
                    errors.append(f"{rid} rank {rank} {model} expected {expected_count} complete graph calls, saw {dict(counts)}")
                for graph in graphs:
                    if not (graph["warmup_graph_ok"] and graph["segments"] > 0 and
                            graph["cuda_replay_order"] == list(range(graph["segments"]))):
                        errors.append(f"{rid} rank {rank} {model} missing capture/signature match or segment replay at call {graph['call']}")
                    for symbol in req.get("required_capture_probes", {}).get(model, []):
                        markers = probes_by_graph.get((graph["pid"],graph["graph"]), {})
                        if not any(k.partition(":")[2] == symbol and v > 0 for k,v in markers.items()):
                            errors.append(f"{rid} rank {rank} captured graph {graph['graph']} lacks {symbol}")
            if not models:
                errors.append(f"{rid} rank {rank} has no expected models")
            records[f"{rid} (rank {rank})"] = model_summary
        if not req.get("ranks"):
            errors.append(f"{rid} has no expected ranks")
    if not expected.get("requests"):
        errors.append("no prespecified serving request expectations")
    return {"ok": not errors, "requests":records, "event_counts":dict(totals),
            "signature_count":len(signatures), "errors":errors}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events",type=Path)
    parser.add_argument("expectations",type=Path)
    args = parser.parse_args()
    report = verify(args.events, json.loads(args.expectations.read_text()))
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["ok"] else 1)
