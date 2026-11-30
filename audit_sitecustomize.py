"""Enable with SENSE_GRAPH_AUDIT_DIR and this directory on the server's PYTHONPATH."""
from contextvars import ContextVar
import functools
import importlib.abc
import importlib.machinery
import json
import os
from pathlib import Path
import sys
import time


target = os.getenv("SENSE_GRAPH_AUDIT_DIR")
runner_name = "sglang.multimodal_gen.runtime.breakable_cuda_graph.runner"
stage_name = "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.sensenova_u1.stages.generation"
graph_name = "sglang.multimodal_gen.runtime.models.sensenova_u1.neo_unify.generation_graph"
batch_now = ContextVar("sense_audit_batch", default=None)
cache_now = ContextVar("sense_audit_cache", default=None)
entry_now = ContextVar("sense_audit_entry", default=None)


def emit(event, **fields):
    batch = batch_now.get()
    if batch is None:
        return
    row = dict(event=event, ns=time.time_ns(), warmup=batch.is_warmup, request=batch.request_id,
               rank=int(os.environ.get("LOCAL_RANK", 0)), **fields)
    if cache_now.get() is not None:
        row.update(cache_now.get())
    with (Path(target) / f"graph-{os.getpid()}.jsonl").open("a") as stream:
        print(json.dumps(row), file=stream)


class Modules(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname not in (stage_name, graph_name, runner_name):
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None:
            return None
        original = spec.loader.exec_module

        def loaded(module):
            original(module)
            if fullname == stage_name:
                cls = module.SenseNovaU1GenerationStage
                forward = cls.forward

                @functools.wraps(forward)
                def observed(self, batch, *args, **kwargs):
                    token = batch_now.set(batch)
                    try:
                        return forward(self, batch, *args, **kwargs)
                    finally:
                        batch_now.reset(token)

                cls.forward = observed
            elif fullname == graph_name:
                cls = module.GenerationGraph
                predict = cls.predict

                @functools.wraps(predict)
                def observed(self, hidden_states, indexes, cache, warmup):
                    layer = cache.layers[0]
                    data = dict(prefix_tokens=layer.flash_prefix_len, layers=len(cache.layers),
                                cache_storage=layer.flash_k_cache.data_ptr())
                    token = cache_now.set(data)
                    try:
                        return predict(self, hidden_states, indexes, cache, warmup)
                    finally:
                        cache_now.reset(token)

                cls.predict = observed
            else:
                runner = module.BaseBreakableCudaGraphRunner
                capture = runner._capture
                replay = runner.replay
                missing = runner._log_signature_miss
                native_replay = module.BreakableCUDAGraph.replay

                @functools.wraps(capture)
                def captured(self, *args, **kwargs):
                    start = time.perf_counter()
                    entry = capture(self, *args, **kwargs)
                    emit("capture", entry=id(entry), segments=entry.num_segments,
                         seconds=time.perf_counter()-start)
                    return entry

                @functools.wraps(replay)
                def replaying(self, entry, kwargs):
                    token = entry_now.set(entry)
                    try:
                        return replay(self, entry, kwargs)
                    finally:
                        entry_now.reset(token)

                @functools.wraps(native_replay)
                def completed(graph):
                    result = native_replay(graph)
                    entry = entry_now.get()
                    if entry is not None and graph is entry.graph:
                        emit("replay", entry=id(entry), segments=entry.num_segments)
                    return result

                @functools.wraps(missing)
                def missed(self, key):
                    emit("signature-miss", signature=repr(key))
                    return missing(self, key)

                runner._capture = captured
                runner.replay = replaying
                runner._log_signature_miss = missed
                module.BreakableCUDAGraph.replay = completed

        spec.loader.exec_module = loaded
        return spec


if target:
    Path(target).mkdir(parents=True, exist_ok=True)
    sys.meta_path.insert(0, Modules())
