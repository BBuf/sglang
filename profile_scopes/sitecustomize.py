"""Add camera output projection ranges to native Hy-Nomas serving traces."""
import importlib.abc
import importlib.machinery
import os
import sys

TARGET = "sglang.multimodal_gen.runtime.models.dits.nomas"


class CameraRangeLoader(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname != TARGET:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            return None
        load_native = spec.loader.exec_module

        def load(module):
            load_native(module)
            from nomas_segment_profile_hook import attach
            attach(module)

        spec.loader.exec_module = load
        return spec


if os.getenv("NOMAS_SEGMENT_PROFILE") == "1":
    if TARGET in sys.modules:
        from nomas_segment_profile_hook import attach
        attach(sys.modules[TARGET])
    else:
        sys.meta_path.insert(0, CameraRangeLoader())
