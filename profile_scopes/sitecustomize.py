"""Mark the native PixelUMM quantization and GEMM calls in a serving trace."""
import functools
import importlib.abc
import importlib.machinery
import os
import sys


def annotate(function, label):
    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        from torch.profiler import record_function
        with record_function(label):
            return function(*args, **kwargs)

    return wrapped


def install(module):
    if module.__name__ == "sglang.kernels":
        previous = module.get_kernel

        @functools.wraps(previous)
        def lookup(op, *args, **kwargs):
            kernel = previous(op, *args, **kwargs)
            if op == "gemm.w8a8_block_fp8_matmul_triton":
                return annotate(kernel, "PixelUMM native GEMM")
            return kernel

        module.get_kernel = lookup
    else:
        module._quantize_block_fp8_activation = annotate(
            module._quantize_block_fp8_activation, "PixelUMM native activation"
        )


TARGETS = {
    "sglang.kernels",
    "sglang.multimodal_gen.runtime.layers.quantization.fp8",
}


class Watch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname not in TARGETS:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        loader = spec.loader.exec_module

        def load(module):
            loader(module)
            install(module)

        spec.loader.exec_module = load
        return spec


if os.getenv("PIXELUMM_PROFILE") == "1":
    for target in TARGETS.intersection(sys.modules):
        install(sys.modules[target])
    sys.meta_path.insert(0, Watch())
