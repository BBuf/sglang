# SPDX-License-Identifier: Apache-2.0
"""JIT launcher for bit-exact LTX-2/LTX-2.3 Video VAE fused norm+SiLU+pad3d."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_SUPPORTED_CHANNELS = (128, 256, 512, 1024, 2048)
_DTYPE_CPP = {
    torch.bfloat16: "bf16_t",
    torch.float16: "fp16_t",
    torch.float32: "float",
}
_DTYPE_TAG = {
    torch.bfloat16: "bf16",
    torch.float16: "fp16",
    torch.float32: "fp32",
}


def _is_cuda_nvidia(t: torch.Tensor) -> bool:
    return t.is_cuda and torch.version.hip is None


@cache_once
def _dummy_f32(device_index: int) -> torch.Tensor:
    return torch.empty(
        1, device=torch.device("cuda", device_index), dtype=torch.float32
    )


def can_use_ltx2_vae_norm_silu_pad3d(
    x: torch.Tensor,
    out_dtype: torch.dtype,
    t_left: int,
    t_right: int,
    h_pad: int,
    w_pad: int,
    *,
    fp32_chain: bool,
    scale_factor: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
) -> bool:
    if not (
        isinstance(x, torch.Tensor)
        and _is_cuda_nvidia(x)
        and not torch.compiler.is_compiling()
        and not (torch.is_grad_enabled() and x.requires_grad)
        and x.dim() == 5
        and x.numel() > 0
        and x.dtype in _DTYPE_CPP
        and out_dtype in _DTYPE_CPP
        and (fp32_chain or x.dtype == out_dtype)
        and x.shape[1] in _SUPPORTED_CHANNELS
        and x.is_contiguous(memory_format=torch.channels_last_3d)
        and x.shape[0] * x.shape[2] * x.shape[3] * x.shape[4] >= 16
        and 0 <= t_left <= 4
        and 0 <= t_right <= 4
        and 0 <= h_pad < x.shape[3]
        and 0 <= w_pad < x.shape[4]
        and x.data_ptr() % 16 == 0
    ):
        return False
    if (scale_factor is None) != (shift is None):
        return False
    if scale_factor is not None:
        assert shift is not None
        if not (
            scale_factor.is_cuda
            and shift.is_cuda
            and scale_factor.device == x.device
            and shift.device == x.device
            and scale_factor.shape == (x.shape[0], x.shape[1])
            and shift.shape == (x.shape[0], x.shape[1])
            and (
                fp32_chain or (scale_factor.dtype == x.dtype and shift.dtype == x.dtype)
            )
        ):
            return False
    return True


@cache_once
def _norm_pad_module(
    in_tag: str,
    out_tag: str,
    in_cpp: str,
    out_cpp: str,
    fp32_chain: bool,
    has_mod: bool,
) -> Module:
    c_flag = "true" if fp32_chain else "false"
    m_flag = "true" if has_mod else "false"
    wrappers = [
        (
            f"c{ch}",
            f"ltx2_vae_norm_pad::NormPadKernel<{in_cpp}, {out_cpp}, {ch}, {c_flag}, {m_flag}>::run",
        )
        for ch in _SUPPORTED_CHANNELS
    ]
    return load_jit(
        f"ltx2_vae_norm_pad_{in_tag}_{out_tag}_f{int(fp32_chain)}_m{int(has_mod)}",
        cuda_files=["diffusion/ltx2_vae_norm_pad.cuh"],
        cuda_wrappers=wrappers,
    )


def ltx2_vae_norm_silu_pad3d(
    x: torch.Tensor,
    out: torch.Tensor,
    eps: float,
    t_left: int,
    t_right: int,
    h_pad: int,
    w_pad: int,
    *,
    fp32_chain: bool,
    write_left_pad: bool = True,
    scale_factor: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
) -> torch.Tensor:
    b, c, t_in, h_in, w_in = x.shape
    _, _, t_out, h_out, w_out = out.shape
    has_mod = scale_factor is not None
    if has_mod:
        assert shift is not None
        sf_f32 = scale_factor.to(dtype=torch.float32).contiguous().view(-1)
        sh_f32 = shift.to(dtype=torch.float32).contiguous().view(-1)
    else:
        sf_f32 = _dummy_f32(x.device.index)
        sh_f32 = sf_f32

    mod = _norm_pad_module(
        _DTYPE_TAG[x.dtype],
        _DTYPE_TAG[out.dtype],
        _DTYPE_CPP[x.dtype],
        _DTYPE_CPP[out.dtype],
        fp32_chain,
        has_mod,
    )
    fn = getattr(mod, f"c{c}")
    in_flat = x.permute(0, 2, 3, 4, 1).reshape(-1)
    out_flat = out.permute(0, 2, 3, 4, 1).reshape(-1)
    fn(
        out_flat,
        in_flat,
        sf_f32,
        sh_f32,
        b,
        t_in,
        h_in,
        w_in,
        t_out,
        h_out,
        w_out,
        t_left,
        t_right,
        h_pad,
        w_pad,
        1 if write_left_pad else 0,
        float(eps),
    )
    return out


def _pad_vec_size(dtype: torch.dtype, channels: int) -> int:
    max_vec = 8 if dtype in (torch.bfloat16, torch.float16) else 4
    for v in (max_vec, 4, 2, 1):
        if channels % v == 0:
            return v
    return 1


def can_use_ltx2_vae_pad3d_ndhwc(
    x: torch.Tensor,
    t_left: int,
    t_right: int,
    h_pad: int,
    w_pad: int,
) -> bool:
    if not (
        isinstance(x, torch.Tensor)
        and _is_cuda_nvidia(x)
        and not torch.compiler.is_compiling()
        and not (torch.is_grad_enabled() and x.requires_grad)
        and x.dim() == 5
        and x.numel() > 0
        and x.dtype in _DTYPE_CPP
        and x.is_contiguous(memory_format=torch.channels_last_3d)
        and t_left >= 0
        and t_right >= 0
        and 0 <= h_pad < x.shape[3]
        and 0 <= w_pad < x.shape[4]
        and x.data_ptr() % 16 == 0
    ):
        return False
    return _pad_vec_size(x.dtype, x.shape[1]) >= 2


@cache_once
def _pad3d_module() -> Module:
    wrappers = []
    for dtype, tag in _DTYPE_TAG.items():
        cpp = _DTYPE_CPP[dtype]
        vecs = (8, 4, 2) if dtype in (torch.bfloat16, torch.float16) else (4, 2)
        for v in vecs:
            wrappers.append(
                (f"{tag}_v{v}", f"ltx2_vae_norm_pad::Pad3dKernel<{cpp}, {v}>::run")
            )
    return load_jit(
        "ltx2_vae_pad3d_ndhwc",
        cuda_files=["diffusion/ltx2_vae_norm_pad.cuh"],
        cuda_wrappers=wrappers,
    )


def ltx2_vae_pad3d_ndhwc(
    x: torch.Tensor,
    out: torch.Tensor,
    t_left: int,
    h_pad: int,
    w_pad: int,
) -> torch.Tensor:
    b, c, t_in, h_in, w_in = x.shape
    _, _, t_out, h_out, w_out = out.shape
    vec = _pad_vec_size(x.dtype, c)
    mod = _pad3d_module()
    fn = getattr(mod, f"{_DTYPE_TAG[x.dtype]}_v{vec}")
    in_flat = x.permute(0, 2, 3, 4, 1).reshape(-1)
    out_flat = out.permute(0, 2, 3, 4, 1).reshape(-1)
    fn(
        out_flat,
        in_flat,
        b,
        c,
        t_in,
        h_in,
        w_in,
        t_out,
        h_out,
        w_out,
        t_left,
        h_pad,
        w_pad,
    )
    return out


__all__ = [
    "can_use_ltx2_vae_norm_silu_pad3d",
    "can_use_ltx2_vae_pad3d_ndhwc",
    "ltx2_vae_norm_silu_pad3d",
    "ltx2_vae_pad3d_ndhwc",
]
