"""Enable only during the B200 diagnosis run. Keep this directory out of timing runs."""

import contextvars
import functools
import hashlib
import importlib.abc
import importlib.machinery
import itertools
import json
import os
from pathlib import Path
import sys
import time

RUNNER = "sglang.multimodal_gen.runtime.breakable_cuda_graph.runner"
WORKER = "sglang.multimodal_gen.runtime.managers.gpu_worker"
DEST = os.environ.get("B200_BCG_AUDIT")
request_scope = contextvars.ContextVar("b200_request_scope", default=None)
call_scope = contextvars.ContextVar("b200_call_scope", default=None)
next_capture = itertools.count(1)


def emit(event, **fields):
    row = dict(request_scope.get() or {})
    row.update(event=event, pid=os.getpid(), monotonic_ns=time.monotonic_ns(), **fields)
    with (Path(DEST) / f"worker-{os.getpid()}.jsonl").open("a") as stream:
        stream.write(json.dumps(row, separators=(",", ":")) + "\n")


def worker_hooks(module):
    original = module.GPUWorker._execute_forward_common

    @functools.wraps(original)
    def traced(self, req, *, log_reqs, **kwargs):
        ids = [rid for item in log_reqs for rid in item.client_request_ids()]
        scope = dict(rank=self.rank, local_rank=self.local_rank, request_ids=ids,
                     warmup=bool(req.is_warmup),
                     internal=bool(req.extra.get("server_internal_prewarm")),
                     width=req.width, height=req.height, frames=req.num_frames,
                     requested_steps=req.num_inference_steps, cfg=req.do_classifier_free_guidance,
                     quality=getattr(req.sampling_params, "quality", None))
        token = request_scope.set(scope)
        try:
            emit("worker_begin")
            result = original(self, req, log_reqs=log_reqs, **kwargs)
            emit("worker_return", error=bool(getattr(result, "error", None)))
            return result
        finally:
            request_scope.reset(token)

    module.GPUWorker._execute_forward_common = traced


def cpu_lengths(value):
    # Reading a CUDA scalar here would change synchronization during the proof.
    if isinstance(value, (list, tuple)):
        return [cpu_lengths(item) for item in value]
    return value if type(value) is int else None


def skey(key):
    return hashlib.sha256(repr(key).encode()).hexdigest()


def runner_hooks(module):
    cls = module.BaseBreakableCudaGraphRunner
    capture, call, replay, drop = cls.capture, cls.__call__, module.BreakableCUDAGraph.replay, cls._drop_entry

    @functools.wraps(capture)
    def traced_capture(self, **kwargs):
        key = self._signature(kwargs)
        had = key in self.entries
        t0 = time.monotonic_ns()
        ok = capture(self, **kwargs)
        if ok and not had:
            entry = self.entries[key]
            entry.graph.b200_receipt_id = next(next_capture)
            emit("capture", graph=entry.graph.b200_receipt_id, signature=skey(key),
                 signature_detail=repr(key), duration_ns=time.monotonic_ns()-t0,
                 segments=entry.num_segments, breaks=len(entry.graph._break_fns),
                 model=type(self.transformer).__qualname__)
        elif not ok:
            emit("capture_rejected", signature=skey(key), blocked=key in self._blocked,
                 reason=self._disabled_reason)
        return ok

    @functools.wraps(call)
    def traced_call(self, **kwargs):
        from sglang.multimodal_gen.runtime.managers.forward_context import get_forward_context_or_none

        key = self._signature(kwargs)
        ctx = get_forward_context_or_none()
        batch = getattr(ctx, "forward_batch", None)
        step = getattr(ctx, "current_timestep", None)
        info = {"runner": self, "key": key, "graphs": []}
        token = call_scope.set(info)
        was_missing = key not in self.entries
        outcome = "exception"
        try:
            result = call(self, **kwargs)
            outcome = "replay" if info["graphs"] else "eager"
            return result
        finally:
            try:
                emit("runner_call", model=type(self.transformer).__qualname__, signature=skey(key),
                     had_entry=not was_missing, blocked=key in self._blocked, disabled=self._disabled_reason,
                     signature_miss=bool(was_missing and self._disabled_reason is None and not self._should_capture_on_call(key)),
                     graphs=info["graphs"], step=step if type(step) is int else None,
                     forward_ids=batch.client_request_ids() if batch is not None else None,
                     prompt_token_lengths=cpu_lengths(getattr(batch, "prompt_seq_lens", None)),
                     negative_token_lengths=cpu_lengths(getattr(batch, "negative_prompt_seq_lens", None)),
                     outcome=outcome)
            finally:
                call_scope.reset(token)

    @functools.wraps(replay)
    def traced_replay(graph, *args, **kwargs):
        result = replay(graph, *args, **kwargs)
        info = call_scope.get()
        if info is not None:
            entry = info["runner"].entries.get(info["key"])
            if entry is not None and entry.graph is graph:
                info["graphs"].append(getattr(graph, "b200_receipt_id", None))
        return result

    @functools.wraps(drop)
    def traced_drop(entry):
        emit("drop", graph=getattr(entry.graph, "b200_receipt_id", None))
        return drop(entry)

    cls.capture = traced_capture
    cls.__call__ = traced_call
    cls._drop_entry = staticmethod(traced_drop)
    module.BreakableCUDAGraph.replay = traced_replay


class AuditLoader(importlib.abc.Loader):
    def __init__(self, original, hook):
        self.original = original
        self.hook = hook

    def create_module(self, spec):
        return self.original.create_module(spec)

    def exec_module(self, module):
        self.original.exec_module(module)
        self.hook(module)
        emit("hook_attached", module_path=module.__file__)


class AuditFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        hook = {WORKER: worker_hooks, RUNNER: runner_hooks}.get(fullname)
        if hook is None:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is not None and spec.loader is not None:
            spec.loader = AuditLoader(spec.loader, hook)
        return spec


if DEST:
    Path(DEST).mkdir(parents=True, exist_ok=True)
    sys.meta_path.insert(0, AuditFinder())
