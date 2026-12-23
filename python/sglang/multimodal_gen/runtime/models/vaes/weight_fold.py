# SPDX-License-Identifier: Apache-2.0
"""Weight folds shared by the VAE decoder fast paths."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

# Output phase a (0..3) of a ConvTranspose2d(k4, s2, p1) equals the sum of these
# 3x3 taps of the original conv applied after a nearest 2x upsample.
UPSAMPLE_TAP_MAP = {0: (2,), 1: (1, 2), 2: (0, 1), 3: (0,)}


def register_weight_fold(module: nn.Module) -> None:
    """Move derived tensors with the decoder without adding checkpoint keys."""
    module.register_buffer("_sgl_folded", None, persistent=False)
    module.register_buffer("_sgl_folded_bias", None, persistent=False)
    module._sgl_folded_key = None
    module.register_load_state_dict_post_hook(_clear_fold)


def _clear_fold(module, incompatible_keys) -> None:
    # Inference tensors have no version counter and a reload can reuse storage.
    module._sgl_folded = module._sgl_folded_bias = module._sgl_folded_key = None


def _weight_key(weight: torch.Tensor) -> tuple | None:
    # Dynamo cannot trace data_ptr(). Checkpoint loads still clear the buffers.
    if torch.compiler.is_compiling():
        return None
    try:
        version = None if weight.is_inference() else weight._version
    except RuntimeError:
        # Layerwise loading can rebind an inference Parameter to regular
        # storage without restoring a version counter.
        version = None
    return (
        id(weight),
        weight.data_ptr(),
        version,
        weight.dtype,
        weight.device,
        weight.stride(),
    )


def folded_vproj(attn: nn.Module) -> tuple[torch.Tensor, torch.Tensor]:
    v, out = attn.to_v, attn.to_out[0]
    key = tuple(_weight_key(p) for p in (v.weight, v.bias, out.weight, out.bias))
    if attn._sgl_folded is None or attn._sgl_folded_key != key:
        w_v, b_v = v.weight.detach().float(), v.bias.detach().float()
        w_o, b_o = out.weight.detach().float(), out.bias.detach().float()
        # Softmax rows sum to one, so the folded bias broadcasts unchanged.
        attn._sgl_folded = (w_o @ w_v).to(v.weight.dtype).contiguous()
        attn._sgl_folded_bias = (w_o @ b_v + b_o).to(v.weight.dtype)
        attn._sgl_folded_key = key
    return attn._sgl_folded, attn._sgl_folded_bias


def folded_upsample_weight(
    module: nn.Module,
    conv: nn.Conv2d,
    *,
    pad_output: bool = False,
    channels_last: bool = False,
    allow_spatial_parallel: bool = False,
) -> torch.Tensor:
    key = (_weight_key(conv.weight), pad_output, channels_last)
    if module._sgl_folded is None or module._sgl_folded_key != key:
        folded = fold_upsample2x_conv2d_weight(
            conv, allow_spatial_parallel=allow_spatial_parallel
        )
        if pad_output:
            folded = F.pad(folded, (0, 0, 0, 0, 0, 32)).contiguous(
                memory_format=torch.channels_last
            )
        elif channels_last:
            folded = folded.contiguous(memory_format=torch.channels_last)
        module._sgl_folded = folded
        module._sgl_folded_key = key
    return module._sgl_folded


def can_fold_upsample_conv(
    conv: nn.Module, *, allow_spatial_parallel: bool = False
) -> bool:
    is_plain = type(conv) is nn.Conv2d
    is_spatial = False
    if not is_plain:
        if not allow_spatial_parallel:
            return False
        from sglang.multimodal_gen.runtime.layers.parallel_conv import (
            SpatialParallelConv2d,
        )

        is_spatial = type(conv) is SpatialParallelConv2d
        if not is_spatial:
            return False
    if (
        conv.kernel_size != (3, 3)
        or conv.stride != (1, 1)
        or conv.dilation != (1, 1)
        or conv.groups != 1
        or conv.padding_mode != "zeros"
    ):
        return False
    if is_plain:
        return conv.padding == (1, 1)
    return (
        conv.padding == (0, 1)
        and conv.height_halo_size == 1
        and conv.height_pad_top == 1
        and conv.height_pad_bottom == 1
        and conv._padding == (0, 0, 0, 0)
    )


def fold_upsample2x_conv2d_weight(
    conv: nn.Conv2d, *, allow_spatial_parallel: bool = False
) -> torch.Tensor:
    """Sum the 3x3 conv taps into the ConvTranspose2d(k4) kernel equal to nearest-2x + conv3x3(p1).

    The sum runs in fp32 and is rounded once to the conv's dtype, so the fold
    differs from the eager chain at rounding level. Keeps the weight's
    channels_last layout when it has one.
    """
    if not can_fold_upsample_conv(conv, allow_spatial_parallel=allow_spatial_parallel):
        raise ValueError(f"Expected a plain Conv2d(k3, s1, p1, zeros), got {conv}")
    w = conv.weight.detach().float()  # [Cout, Cin, 3, 3]
    cout, cin = w.shape[:2]
    wt = w.new_zeros(cin, cout, 4, 4)  # ConvTranspose2d layout
    for a in range(4):
        for b in range(4):
            acc = w.new_zeros(cout, cin)
            for i in UPSAMPLE_TAP_MAP[a]:
                for j in UPSAMPLE_TAP_MAP[b]:
                    acc += w[:, :, i, j]
            wt[:, :, a, b] = acc.t()
    wt = wt.to(conv.weight.dtype)
    if conv.weight.is_contiguous(memory_format=torch.channels_last):
        wt = wt.contiguous(memory_format=torch.channels_last)
    return wt.to(conv.weight.device)
