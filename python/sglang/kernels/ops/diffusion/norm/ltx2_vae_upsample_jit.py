# SPDX-License-Identifier: Apache-2.0
"""JIT launcher for bit-exact LTX-2/LTX-2.3 Video VAE NDHWC depth-to-space upsampling."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_SUPPORTED_STRIDE_PRODUCTS = (2, 4, 8)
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


def can_use_ltx2_vae_upsample_ndhwc(
    conv_out: torch.Tensor,
    res_in: torch.Tensor | None,
    stride: tuple[int, int, int],
    upscale_factor: int,
    trim_start: int,
) -> bool:
    st, sh, sw = stride
    s_prod = st * sh * sw
    if not (
        isinstance(conv_out, torch.Tensor)
        and _is_cuda_nvidia(conv_out)
        and not torch.compiler.is_compiling()
        and not (torch.is_grad_enabled() and conv_out.requires_grad)
        and conv_out.dim() == 5
        and conv_out.numel() > 0
        and conv_out.dtype in _DTYPE_CPP
        and s_prod in _SUPPORTED_STRIDE_PRODUCTS
        and upscale_factor > 0
        and 0 <= trim_start < st
        and conv_out.shape[1] % s_prod == 0
        and (conv_out.shape[1] // s_prod) % 64 == 0
        and conv_out.shape[2] * st > trim_start
        and conv_out.is_contiguous(memory_format=torch.channels_last_3d)
        and conv_out.data_ptr() % 16 == 0
    ):
        return False
    c_out = conv_out.shape[1] // s_prod
    if res_in is not None:
        if not (
            isinstance(res_in, torch.Tensor)
            and res_in.is_cuda
            and res_in.device == conv_out.device
            and res_in.dtype == conv_out.dtype
            and not (torch.is_grad_enabled() and res_in.requires_grad)
            and res_in.dim() == 5
            and res_in.shape[0] == conv_out.shape[0]
            and res_in.shape[2:] == conv_out.shape[2:]
            and res_in.shape[1] % s_prod == 0
            and s_prod % upscale_factor == 0
            and (res_in.shape[1] // s_prod) * (s_prod // upscale_factor) == c_out
            and res_in.is_contiguous(memory_format=torch.channels_last_3d)
            and res_in.data_ptr() % 16 == 0
        ):
            return False
    return True


@cache_once
def _upsample_module(tag: str, cpp: str) -> Module:
    wrappers = []
    for s_prod in _SUPPORTED_STRIDE_PRODUCTS:
        for has_res in (False, True):
            r_flag = "true" if has_res else "false"
            wrappers.append(
                (
                    f"s{s_prod}_r{int(has_res)}",
                    f"ltx2_vae_upsample::UpsampleKernel<{cpp}, {s_prod}, {r_flag}>::run",
                )
            )
    return load_jit(
        f"ltx2_vae_upsample_{tag}",
        cuda_files=["diffusion/ltx2_vae_upsample.cuh"],
        cuda_wrappers=wrappers,
    )


def ltx2_vae_upsample_ndhwc(
    conv_out: torch.Tensor,
    res_in: torch.Tensor | None,
    stride: tuple[int, int, int],
    trim_start: int,
) -> torch.Tensor:
    b, c_conv, t_in, h_in, w_in = conv_out.shape
    st, sh, sw = stride
    s_prod = st * sh * sw
    c_out = c_conv // s_prod
    t_out = t_in * st - trim_start
    h_out = h_in * sh
    w_out = w_in * sw
    has_res = res_in is not None
    c_res = (res_in.shape[1] // s_prod) if has_res else 0

    out = torch.empty(
        (b, c_out, t_out, h_out, w_out),
        device=conv_out.device,
        dtype=conv_out.dtype,
        memory_format=torch.channels_last_3d,
    )
    mod = _upsample_module(_DTYPE_TAG[conv_out.dtype], _DTYPE_CPP[conv_out.dtype])
    fn = getattr(mod, f"s{s_prod}_r{int(has_res)}")
    conv_flat = conv_out.permute(0, 2, 3, 4, 1).reshape(-1)
    res_flat = res_in.permute(0, 2, 3, 4, 1).reshape(-1) if has_res else conv_flat
    out_flat = out.permute(0, 2, 3, 4, 1).reshape(-1)
    fn(
        out_flat,
        conv_flat,
        res_flat,
        b,
        c_out,
        c_res,
        t_in,
        h_in,
        w_in,
        t_out,
        h_out,
        w_out,
        st,
        sh,
        sw,
        trim_start,
    )
    return out


__all__ = [
    "can_use_ltx2_vae_upsample_ndhwc",
    "ltx2_vae_upsample_ndhwc",
]
