"""Private hooks for SGLang at 3bf0295dc495862fadf1954e1dae5b6d81735c3c."""
from collections import Counter
from contextvars import ContextVar
from functools import wraps
import hashlib
from importlib.machinery import PathFinder
import itertools
import json
import os
import sys
import time
from weakref import WeakKeyDictionary

ROOT = "sglang.multimodal_gen.runtime."
WORKER = ROOT + "managers.gpu_worker"
RUNNER = ROOT + "breakable_cuda_graph.runner"
FORWARD = ROOT + "managers.forward_context"
DENOISE = ROOT + "pipelines_core.stages.denoising"
SRT = "sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph"
_request = ContextVar("audit_worker_request", default=None)
_call = ContextVar("audit_dit_call", default=None)
_capture = ContextVar("audit_capture", default=None)
_graph = ContextVar("audit_graph_replay", default=None)
_ids = itertools.count(1)
_graph_ids = WeakKeyDictionary()
_signature_defs = set()
_file = None
_file_pid = None
_hooked_modules = set()


def graph_id(graph):
    key = _graph_ids.get(graph)
    if key is None:
        key = next(_ids)
        _graph_ids[graph] = key
    return key


def emit(event, **fields):
    global _file, _file_pid
    pid = os.getpid()
    if _file_pid != pid:
        directory = os.environ["B200_BCG_AUDIT_DIR"]
        os.makedirs(directory, exist_ok=True)
        _file = open(os.path.join(directory, f"events-{pid}.jsonl"), "a", buffering=1)
        _file_pid = pid
    body = {"event": event, "pid": pid, "time_ns": time.monotonic_ns()}
    if _request.get():
        body.update(_request.get())
    if _call.get():
        body.update(_call.get()["fields"])
    if _capture.get():
        body.update(_capture.get())
    body.update(fields)
    _file.write(json.dumps(body, separators=(",", ":"), allow_nan=False) + "\n")


def sig_digest(key):
    raw = json.dumps(key, separators=(",", ":"), ensure_ascii=True)
    digest = hashlib.sha256(raw.encode()).hexdigest()
    if (os.getpid(), digest) not in _signature_defs:
        emit("signature", signature=digest, fields=key)
        _signature_defs.add((os.getpid(), digest))
    return digest


def patch(owner, name, make):
    original = getattr(owner, name)
    setattr(owner, name, wraps(original)(make(original)))


def req_ids(req):
    return req.client_request_ids()


def simple(value):
    return value if isinstance(value, (int, float, bool, str)) or value is None else type(value).__name__


def req_data(req):
    return {k: simple(getattr(req, k, None)) for k in
            ("width", "height", "num_frames", "num_inference_steps", "quality",
             "num_outputs_per_prompt", "guidance_scale", "true_cfg_scale")}


def install_worker(mod):
    def wrap(fn):
        def run(self, req, *args, **kw):
            group = kw["log_reqs"]
            ids = [item for each in group for item in req_ids(each)]
            scope = {"rank": int(self.rank), "ids": list(dict.fromkeys(ids)),
                     "worker_batch": next(_ids),
                     "warmup": bool(req.is_warmup or req.extra.get("server_internal_prewarm")
                                    or req.extra.get("server_warmup_rewarm"))}
            token = _request.set(scope)
            try:
                emit("request_begin", members=[req_data(each) for each in group])
                result = fn(self, req, *args, **kw)
                emit("request_end", error=bool(getattr(result, "error", None)))
                return result
            except BaseException as exc:
                emit("request_error", error_type=type(exc).__name__)
                raise
            finally:
                _request.reset(token)
        return run
    patch(mod.GPUWorker, "_execute_forward_common", wrap)


def live_context():
    loaded = sys.modules.get(FORWARD)
    ctx = loaded.get_forward_context_or_none() if loaded else None
    req = getattr(ctx, "forward_batch", None)
    return {"step": simple(getattr(ctx, "current_timestep", None)),
            "forward_ids": req_ids(req) if req else [],
            "negative": simple(getattr(req, "is_cfg_negative", None)),
            "quality": simple(getattr(req, "quality", None))}


def install_runner(mod):
    cls = mod.BaseBreakableCudaGraphRunner
    def capture(fn):
        def run(self, **kw):
            key = self._signature(kw)
            digest = sig_digest(key)
            old = self.entries.get(key)
            scope = {"capture_call": next(_ids), "model": type(self.transformer).__name__,
                     "signature": digest, **live_context()}
            token = _capture.set(scope)
            try:
                result = fn(self, **kw)
                entry = self.entries.get(key)
                if result and entry is not None and entry is not old:
                    emit("capture_admitted", graph=graph_id(entry.graph), segments=len(entry.graph._segments))
                elif not result:
                    emit("capture_unavailable", disabled=self._disabled_reason, blocked=key in self._blocked)
                else:
                    emit("capture_existing", graph=graph_id(entry.graph) if entry else None)
                return result
            finally:
                _capture.reset(token)
        return run
    patch(cls, "capture", capture)
    def call(fn):
        def run(self, **kw):
            key = self._signature(kw)
            digest = sig_digest(key)
            record = {"fields":{"call":next(_ids), "model":type(self.transformer).__name__,
                                "signature":digest, **live_context()}, "finished_graphs":0}
            entry = self.entries.get(key)
            token = _call.set(record)
            try:
                emit("dit_call", prior_hit=entry is not None,
                     disabled=self._disabled_reason, blocked=key in self._blocked)
                result = fn(self, **kw)
                if not record["finished_graphs"]:
                    reason = ("disabled" if self._disabled_reason else "blocked" if key in self._blocked
                              else "signature_miss" if entry is None else "no_cuda_replay_on_hit")
                    emit("eager_fallback", reason=reason)
                emit("dit_return", replay_graphs=record["finished_graphs"])
                return result
            except BaseException as exc:
                emit("dit_error", error_type=type(exc).__name__)
                raise
            finally:
                _call.reset(token)
        return run
    patch(cls, "__call__", call)
    def reset(fn):
        def run(self, *args, **kw):
            emit("runner_reset", model=type(self.transformer).__name__,
                 graphs=[graph_id(e.graph) for e in self.entries.values()],
                 disabled=kw.get("disabled_reason"))
            return fn(self, *args, **kw)
        return run
    patch(cls, "reset", reset)


def install_srt(mod):
    def register_break(fn):
        def run(self, callback):
            index = len(self.cuda_graph._break_fns)
            def measured():
                with mod.torch.profiler.record_function(f"Klein/eager_break/{index}"):
                    return callback()
            return fn(self, measured)
        return run
    patch(mod.BreakableCUDAGraphCapture, "register_eager_call", register_break)
    def capture_enter(fn):
        def run(self):
            result = fn(self)
            if _capture.get():
                emit("capture_region_begin", graph=graph_id(self.cuda_graph))
            return result
        return run
    def capture_exit(fn):
        def run(self, *args):
            try:
                result = fn(self, *args)
            except BaseException as exc:
                if _capture.get():
                    emit("capture_region_error", graph=graph_id(self.cuda_graph), error_type=type(exc).__name__)
                raise
            if _capture.get():
                emit("capture_region_end", graph=graph_id(self.cuda_graph), ok=args[0] is None,
                     segments=len(self.cuda_graph._segments), breaks=len(self.cuda_graph._break_fns))
            return result
        return run
    patch(mod.BreakableCUDAGraphCapture, "__enter__", capture_enter)
    patch(mod.BreakableCUDAGraphCapture, "__exit__", capture_exit)

    def replay_graph(fn):
        def run(self):
            call = _call.get()
            if call is None:
                return fn(self)
            state = {"index": {id(s): i for i, s in enumerate(self._segments)}, "seen": []}
            token = _graph.set(state)
            try:
                result = fn(self)
                call["finished_graphs"] += 1
                emit("graph_replayed", graph=graph_id(self), segments=len(self._segments),
                     breaks=len(self._break_fns), cuda_replay_order=state["seen"])
                return result
            finally:
                _graph.reset(token)
        return run
    patch(mod.BreakableCUDAGraph, "replay", replay_graph)

    def cuda_replay(fn):
        def run(self, *args, **kw):
            scope = _graph.get()
            if scope is None:
                return fn(self, *args, **kw)
            index = scope["index"].get(id(self), -1)
            with mod.torch.profiler.record_function(f"Klein/cuda_segment/{index}"):
                result = fn(self, *args, **kw)
            scope["seen"].append(index)
            return result
        return run
    patch(mod.torch.cuda.CUDAGraph, "replay", cuda_replay)


def install_denoise(mod):
    def maybe_runner(fn):
        def run(self, current_model):
            result = fn(self, current_model)
            if result is None and _request.get():
                emit("dit_bypass", model=type(current_model).__name__, **live_context())
            return result
        return run
    patch(mod.DenoisingStage, "_maybe_get_bcg_runner", maybe_runner)


def install_probe(mod, paths):
    for path in paths:
        owner = mod
        names = path.split(".")
        for name in names[:-1]:
            owner = getattr(owner, name)
        def wrapper(fn, qual=mod.__name__ + ":" + path):
            def run(*args, **kw):
                # Record only normal Python wrappers around dispatched CUDA operations.
                # Prove executed device kernels separately in the profiler trace.
                cap = sys.modules[SRT].get_breakable_capture_recorder() if SRT in sys.modules else None
                if cap and cap._current_graph is not None and _capture.get():
                    scope = _capture.get()
                    counter = scope.setdefault("_probe_counts", Counter())
                    segment = len(cap.cuda_graph._segments)
                    counter[f"{segment}:{qual}"] += 1
                return fn(*args, **kw)
            return run
        patch(owner, names[-1], wrapper)


def activate():
    targets = {SRT:install_srt, RUNNER:install_runner, WORKER:install_worker, DENOISE:install_denoise}
    probes = {}
    for item in filter(None, os.environ.get("B200_BCG_AUDIT_PROBES", "").split(",")):
        module, path = item.split(":", 1)
        probes.setdefault(module, []).append(path)

    def install(mod):
        name = mod.__name__
        if name in _hooked_modules:
            return
        if name in targets:
            targets[name](mod)
        if name in probes:
            install_probe(mod, probes[name])
        _hooked_modules.add(name)

    class Loader:
        def __init__(self, base):
            self.base = base
        def create_module(self, spec):
            return self.base.create_module(spec)
        def exec_module(self, mod):
            self.base.exec_module(mod)
            install(mod)
        def __getattr__(self, name):
            return getattr(self.base, name)

    class Finder:
        def find_spec(self, name, path=None, target=None):
            if name not in targets and name not in probes:
                return None
            spec = PathFinder.find_spec(name, path, target)
            if spec is not None and spec.loader is not None:
                spec.loader = Loader(spec.loader)
            return spec
    sys.meta_path.insert(0, Finder())
    for name in {*targets, *probes}:
        if name in sys.modules:
            install(sys.modules[name])
