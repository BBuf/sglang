# SPDX-License-Identifier: Apache-2.0
"""Spatial Winograd Conv3D with Triton transforms and batched GEMMs.

A tile has 16 (F2) or 36 (F4) transform coordinates. Each coordinate is
one GEMM over input channels and all three temporal taps.
"""

import math
from math import gcd

import torch
import triton
import triton.language as tl


@triton.jit
def _input_1d(d, TILE: tl.constexpr):
    if TILE == 2:
        return (d[0] - d[2], d[1] + d[2], d[2] - d[1], d[1] - d[3])
    else:
        odd1 = d[3] - 4 * d[1]
        even1 = d[4] - 4 * d[2]
        odd2 = 2 * (d[3] - d[1])
        even2 = d[4] - d[2]
        return (
            4 * d[0] - 5 * d[2] + d[4],
            even1 + odd1,
            even1 - odd1,
            even2 + odd2,
            even2 - odd2,
            4 * d[1] - 5 * d[3] + d[5],
        )


@triton.jit
def _output_1d(d, TILE: tl.constexpr):
    if TILE == 2:
        return (d[0] + d[1] + d[2], d[1] - d[2] - d[3])
    else:
        s12, d12 = d[1] + d[2], d[1] - d[2]
        s34, d34 = d[3] + d[4], d[3] - d[4]
        return (d[0] + s12 + s34, d12 + 2 * d34, s12 + 4 * s34, d12 + 8 * d34 + d[5])


@triton.jit
def _store_input_columns(
    horizontal, packed, dst, plane: tl.constexpr, TILE: tl.constexpr
):
    for j in tl.static_range(TILE + 2):
        column = ()
        for i in tl.static_range(TILE + 2):
            column += (horizontal[i][j],)
        values_out = _input_1d(column, TILE)
        for i in tl.static_range(TILE + 2):
            tl.store(packed + dst + (i * (TILE + 2) + j) * plane, values_out[i])


@triton.jit
def _cat_pad_winograd_pack(
    x,
    history,
    packed,
    next_history,
    D: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    HISTORY: tl.constexpr,
    TILE: tl.constexpr,
    REUSE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # H and W are the unpadded spatial dimensions. Each CTA handles a channel
    # block of one spatial tile and temporal tap.
    tw: tl.constexpr = tl.cdiv(W, TILE)
    tiles: tl.constexpr = tl.cdiv(H, TILE) * tw
    spatial = tl.program_id(0) // (C // BLOCK)
    channel = tl.program_id(0) % (C // BLOCK) * BLOCK + tl.arange(0, BLOCK)
    z = tl.program_id(1)
    if REUSE:
        frame = z
        dst = (spatial * D + frame) * C + channel
        plane: tl.constexpr = tiles * D * C
        keep = frame >= D - 2
    else:
        output_frame, tap = z // 3, z % 3
        frame = output_frame + tap
        dst = ((output_frame * tiles + spatial) * 3 + tap) * C + channel
        plane: tl.constexpr = (D - 2) * tiles * 3 * C
        # The final output frame owns its final two taps.
        keep = (output_frame == D - 3) & (tap >= 1)

    if HISTORY:
        src = tl.where(
            frame < 2,
            history + (frame - 2 + HISTORY) * H * W * C,
            x + (frame - 2) * H * W * C,
        )
    else:
        src = x + (frame - 2) * H * W * C
    y, col = (spatial // tw) * TILE, (spatial % tw) * TILE
    horizontal = ()
    for i in tl.static_range(TILE + 2):
        values = ()
        for j in tl.static_range(TILE + 2):
            iy, ix = y + i - 1, col + j - 1
            off = (iy * W + ix) * C + channel
            valid = (frame >= 2 - HISTORY) & (iy >= 0) & (iy < H) & (ix >= 0) & (ix < W)
            v = tl.load(src + off, mask=valid, other=0)
            if 1 <= i and i <= TILE and 1 <= j and j <= TILE:
                # Only the interior of each tile owns these cache elements.
                tl.store(
                    next_history + (frame - D + 2) * H * W * C + off,
                    v,
                    mask=keep & (iy < H) & (ix < W),
                )
            values += (v.to(tl.float32),)
        horizontal += (_input_1d(values, TILE),)
    _store_input_columns(horizontal, packed, dst, plane, TILE)


@triton.jit
def _pack(
    x,
    packed,
    D: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    TILE: tl.constexpr,
    REUSE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    th: tl.constexpr = tl.cdiv(H - 2, TILE)
    tw: tl.constexpr = tl.cdiv(W - 2, TILE)
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    channel = idx % C
    if REUSE:
        row = idx // C
        frame = row // (th * tw)
        dst = ((row % (th * tw)) * D + frame) * C + channel
        plane = th * tw * D * C
    else:
        row = idx // (3 * C)
        frame = row // (th * tw) + idx // C % 3
        dst = idx
        plane = (D - 2) * th * tw * 3 * C

    y, x0 = TILE * (row // tw % th), TILE * (row % tw)
    origin = ((frame * H + y) * W + x0) * C + channel
    # Apply the 1-D transform across columns, then across rows of each tile.
    horizontal = ()
    for i in tl.static_range(TILE + 2):
        values = ()
        for j in tl.static_range(TILE + 2):
            ptr = x + origin + (i * W + j) * C
            if (H - 2) % TILE or (W - 2) % TILE:
                v = tl.load(ptr, mask=(y + i < H) & (x0 + j < W), other=0)
            else:
                v = tl.load(ptr)
            values += (v.to(tl.float32),)
        horizontal += (_input_1d(values, TILE),)
    _store_input_columns(horizontal, packed, dst, plane, TILE)


@triton.jit
def _unpack(
    products,
    out,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    ROWS: tl.constexpr,
    TILE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = idx // C
    th: tl.constexpr = tl.cdiv(H, TILE)
    tw: tl.constexpr = tl.cdiv(W, TILE)
    frame = row // (th * tw)
    y, x = TILE * (row // tw % th), TILE * (row % tw)
    origin = ((frame * H + y) * W + x) * C + idx % C
    horizontal = ()
    for i in tl.static_range(TILE + 2):
        values = ()
        for j in tl.static_range(TILE + 2):
            mode = i * (TILE + 2) + j
            values += (tl.load(products + idx + mode * ROWS * C).to(tl.float32),)
        horizontal += (_output_1d(values, TILE),)
    for j in tl.static_range(TILE):
        column = ()
        for i in tl.static_range(TILE + 2):
            column += (horizontal[i][j],)
        values_out = _output_1d(column, TILE)
        for i in tl.static_range(TILE):
            ptr = out + origin + (i * W + j) * C
            if H % TILE or W % TILE:
                tl.store(ptr, values_out[i], mask=(y + i < H) & (x + j < W))
            else:
                tl.store(ptr, values_out[i])


def _pack_weight(weight, tile):
    if tile == 2:
        coefficients = [[1, 0, 0], [0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0, 0, 1]]
    else:
        coefficients = [
            [1 / 4, 0, 0],
            [-1 / 6, -1 / 6, -1 / 6],
            [-1 / 6, 1 / 6, -1 / 6],
            [1 / 24, 1 / 12, 1 / 6],
            [1 / 24, -1 / 12, 1 / 6],
            [0, 0, 1],
        ]
    g = weight.new_tensor(coefficients, dtype=torch.float32)
    transformed = torch.einsum("ui,octij,vj->uvotc", g, weight.float(), g)
    return (
        transformed.reshape((tile + 2) ** 2, weight.size(0), -1)
        .half()
        .contiguous()
        .transpose(1, 2)
    )


# Byte budget for the FP32 F(2,3) Winograd transform buffer so spatial strip
# chunking bounds workspace memory to ~<=1 GiB even at 720p/1080p/4K.
_FP32_PACKED_BUDGET_BYTES = 1 << 30
_FP32_MIN_CHANNELS = 96
_FP32_BLOCK_C = 128


@triton.jit
def _pow2_scale_from_amax(amax_ptr):
    amax = tl.load(amax_ptr).to(tl.float32)
    bits = amax.to(tl.int32, bitcast=True)
    exp_biased = (bits >> 23) & 0xFF
    valid = (exp_biased > 0) & (exp_biased < 255)
    exp = exp_biased - 127
    # Map max|x| into [256, 512) via exact power-of-2 shift so 4*max|x| < 2048
    # stays far below FP16 max (65504) and avoids FP16 subnormals.
    k = tl.maximum(tl.minimum(8 - exp, 120), -120)
    inv_s = tl.where(valid, ((127 + k) << 23).to(tl.float32, bitcast=True), 1.0)
    out_s = tl.where(valid, ((127 - k) << 23).to(tl.float32, bitcast=True), 1.0)
    return inv_s, out_s


@triton.jit
def _pack_f2_fp32(
    x_ptr,
    hist_ptr,
    packed_ptr,
    next_hist_ptr,
    amax_ptr,
    y_tile_off,
    th_strip,
    D: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    FUSE_CACHE: tl.constexpr,
    HISTORY: tl.constexpr,
    TW: tl.constexpr,
    REUSE: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    c_blocks: tl.constexpr = tl.cdiv(C, BLOCK_C)
    pid0 = tl.program_id(0).to(tl.int64)
    c_blk = pid0 % c_blocks
    spatial_s = pid0 // c_blocks
    tx = (spatial_s % TW).to(tl.int32)
    ty_s = (spatial_s // TW).to(tl.int32)
    ty = y_tile_off + ty_s
    z = tl.program_id(1)

    c = (c_blk * BLOCK_C).to(tl.int32) + tl.arange(0, BLOCK_C)
    c_mask = c < C
    c64 = c.to(tl.int64)

    inv_scale, _ = _pow2_scale_from_amax(amax_ptr)
    tiles_strip = th_strip.to(tl.int64) * TW
    hw_c = tl.full([], H, tl.int64) * W * C

    if REUSE:
        frame = z
        plane = tiles_strip * D * C
        keep = frame >= D - 2
        dst = (spatial_s * D + frame) * C + c64
    else:
        out_f = z // 3
        tap = z % 3
        frame = out_f + tap
        plane = (D - 2) * tiles_strip * 3 * C
        keep = (out_f == D - 3) & (tap >= 1)
        dst = ((out_f.to(tl.int64) * tiles_strip + spatial_s) * 3 + tap) * C + c64

    if FUSE_CACHE:
        if HISTORY > 0:
            src_base = tl.where(
                frame < 2,
                hist_ptr + (frame - 2 + HISTORY).to(tl.int64) * hw_c,
                x_ptr + (frame - 2).to(tl.int64) * hw_c,
            )
            f_valid = frame >= (2 - HISTORY)
        else:
            src_base = x_ptr + (frame - 2).to(tl.int64) * hw_c
            f_valid = frame >= 2
        y_base = ty * 2 - 1
        x_base = tx * 2 - 1
    else:
        src_base = x_ptr + frame.to(tl.int64) * hw_c
        f_valid = True
        y_base = ty * 2
        x_base = tx * 2

    horizontal = ()
    for i in tl.static_range(4):
        iy = y_base + i
        y_ok = f_valid & (iy >= 0) & (iy < H)
        row_vals = ()
        for j in tl.static_range(4):
            ix = x_base + j
            ok = y_ok & (ix >= 0) & (ix < W) & c_mask
            off = (iy.to(tl.int64) * W + ix.to(tl.int64)) * C + c64
            v = tl.load(src_base + off, mask=ok, other=0.0).to(tl.float32)
            if FUSE_CACHE and (i == 1 or i == 2) and (j == 1 or j == 2):
                nh_ok = keep & (iy >= 0) & (iy < H) & (ix >= 0) & (ix < W) & c_mask
                nh_off = (frame - D + 2).to(tl.int64) * hw_c + off
                tl.store(next_hist_ptr + nh_off, v, mask=nh_ok)
            row_vals += (v * inv_scale,)
        horizontal += (
            (
                row_vals[0] - row_vals[2],
                row_vals[1] + row_vals[2],
                row_vals[2] - row_vals[1],
                row_vals[1] - row_vals[3],
            ),
        )

    for j in tl.static_range(4):
        c0 = horizontal[0][j] - horizontal[2][j]
        c1 = horizontal[1][j] + horizontal[2][j]
        c2 = horizontal[2][j] - horizontal[1][j]
        c3 = horizontal[1][j] - horizontal[3][j]
        tl.store(packed_ptr + dst + (0 * 4 + j) * plane, c0.to(tl.float16), mask=c_mask)
        tl.store(packed_ptr + dst + (1 * 4 + j) * plane, c1.to(tl.float16), mask=c_mask)
        tl.store(packed_ptr + dst + (2 * 4 + j) * plane, c2.to(tl.float16), mask=c_mask)
        tl.store(packed_ptr + dst + (3 * 4 + j) * plane, c3.to(tl.float16), mask=c_mask)


@triton.jit
def _unpack_f2_fp32_epilogue(
    prods_ptr,
    out_ptr,
    bias_ptr,
    res_ptr,
    amax_ptr,
    w_out_scale,
    y_tile_off,
    th_strip,
    rows,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    TW: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_RES: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    c_blocks: tl.constexpr = tl.cdiv(C, BLOCK_C)
    pid = tl.program_id(0).to(tl.int64)
    c_blk = pid % c_blocks
    row = pid // c_blocks
    c = (c_blk * BLOCK_C).to(tl.int32) + tl.arange(0, BLOCK_C)
    c_mask = c < C
    c64 = c.to(tl.int64)

    _, act_out_scale = _pow2_scale_from_amax(amax_ptr)

    tiles_strip = th_strip.to(tl.int64) * TW
    frame = row // tiles_strip
    spatial_s = row % tiles_strip
    ty = y_tile_off + (spatial_s // TW).to(tl.int32)
    tx = (spatial_s % TW).to(tl.int32)
    y = ty * 2
    x = tx * 2

    if HAS_BIAS:
        bval = tl.load(bias_ptr + c64, mask=c_mask, other=0.0).to(tl.float32)

    base_p = row * C + c64
    stride_m = rows.to(tl.int64) * C
    horiz = ()
    for i in tl.static_range(4):
        m0 = tl.load(
            prods_ptr + base_p + (i * 4 + 0) * stride_m, mask=c_mask, other=0.0
        ).to(tl.float32)
        m1 = tl.load(
            prods_ptr + base_p + (i * 4 + 1) * stride_m, mask=c_mask, other=0.0
        ).to(tl.float32)
        m2 = tl.load(
            prods_ptr + base_p + (i * 4 + 2) * stride_m, mask=c_mask, other=0.0
        ).to(tl.float32)
        m3 = tl.load(
            prods_ptr + base_p + (i * 4 + 3) * stride_m, mask=c_mask, other=0.0
        ).to(tl.float32)
        horiz += ((m0 + m1 + m2, m1 - m2 - m3),)

    for j in tl.static_range(2):
        # Multiply activation and weight power-of-2 scales sequentially so
        # extreme complementary exponents cannot overflow the product.
        o0 = ((horiz[0][j] + horiz[1][j] + horiz[2][j]) * act_out_scale) * w_out_scale
        o1 = ((horiz[1][j] - horiz[2][j] - horiz[3][j]) * act_out_scale) * w_out_scale
        if HAS_BIAS:
            o0 = o0 + bval
            o1 = o1 + bval
        ix = x + j
        if ix < W:
            if y < H:
                off0 = ((frame * H + y) * W + ix) * C + c64
                if HAS_RES:
                    o0 = o0 + tl.load(res_ptr + off0, mask=c_mask, other=0.0).to(
                        tl.float32
                    )
                tl.store(out_ptr + off0, o0, mask=c_mask)
            if y + 1 < H:
                off1 = ((frame * H + (y + 1)) * W + ix) * C + c64
                if HAS_RES:
                    o1 = o1 + tl.load(res_ptr + off1, mask=c_mask, other=0.0).to(
                        tl.float32
                    )
                tl.store(out_ptr + off1, o1, mask=c_mask)


def _pack_weight_f2_fp32(weight: torch.Tensor) -> tuple[torch.Tensor, float]:
    coefficients = [[1, 0, 0], [0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0, 0, 1]]
    g = weight.new_tensor(coefficients, dtype=torch.float32)
    transformed = torch.einsum("ui,octij,vj->uvotc", g, weight.float(), g).reshape(
        16, weight.size(0), -1
    )
    w_amax = float(transformed.abs().amax().item())
    if math.isfinite(w_amax) and w_amax > 0.0:
        w_exp = math.frexp(w_amax)[1] - 1
        kw = max(-120, min(120, 3 - w_exp))
        w_inv_scale = math.ldexp(1.0, kw)
        w_out_scale = math.ldexp(1.0, -kw)
        transformed = transformed * w_inv_scale
    else:
        w_out_scale = 1.0
    filt = transformed.half().contiguous().transpose(1, 2)
    return filt, w_out_scale


def _try_winograd_conv3d_fp32(
    x: torch.Tensor,
    weight: torch.Tensor,
    packed_weights: dict,
    *,
    fuse_cache: bool,
    history: torch.Tensor | None,
    bias: torch.Tensor | None,
    residual: torch.Tensor | None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None:
    if not torch.backends.cudnn.allow_tf32:
        return None
    _, cin, depth, height, width = x.shape
    if fuse_cache:
        depth, height, width = depth + 2, height + 2, width + 2
    cout = weight.size(0)
    if min(cin, cout) < _FP32_MIN_CHANNELS or min(depth, height, width) < 3:
        return None
    out_d, out_h, out_w = depth - 2, height - 2, width - 2
    if bias is not None and not (
        bias.is_cuda
        and bias.device == x.device
        and bias.dtype == torch.float32
        and bias.ndim == 1
        and bias.shape[0] == cout
        and bias.is_contiguous()
    ):
        return None
    fuse_res = False
    if residual is not None:
        if not (
            residual.is_cuda
            and residual.device == x.device
            and residual.dtype == torch.float32
            and residual.shape == (1, cout, out_d, out_h, out_w)
        ):
            return None
        fuse_res = residual.is_contiguous(memory_format=torch.channels_last_3d)

    reuse = depth == 6
    if not reuse and out_d * 3 > 65535:
        return None
    th_total = (out_h + 1) // 2
    tw = (out_w + 1) // 2
    packed_c = (depth if reuse else 3) * cin
    # Byte-budgeted spatial tile-row strip chunking keeps workspace <= ~1 GiB.
    max_rows = max(1, _FP32_PACKED_BUDGET_BYTES // (16 * packed_c * 2))
    rows_per_tile_row = tw * (1 if reuse else out_d)
    max_th = max(1, max_rows // rows_per_tile_row)

    amax = (
        torch.maximum(
            torch.linalg.vector_norm(x, ord=float("inf")),
            torch.linalg.vector_norm(history, ord=float("inf")),
        )
        if fuse_cache and history is not None
        else torch.linalg.vector_norm(x, ord=float("inf"))
    )
    out = x.new_empty((1, out_d, out_h, out_w, cout), dtype=torch.float32)
    next_history = None
    if fuse_cache:
        next_history = torch.empty(
            (1, cin, 2, out_h, out_w),
            device=x.device,
            dtype=torch.float32,
            memory_format=torch.channels_last_3d,
        )

    with torch.autocast("cuda", enabled=False):
        try:
            version = None if weight.is_inference() else weight._version
        except RuntimeError:
            version = None
        signature = (id(weight), weight.data_ptr(), version)
        stream = torch.cuda.current_stream(weight.device)
        cache_key = ("f2_fp32",)
        entry = packed_weights.get(cache_key)
        if entry is None or entry[0] != signature:
            filt, w_out_scale = _pack_weight_f2_fp32(weight)
            ready = stream.record_event()
            packed_weights[cache_key] = (signature, filt, w_out_scale, stream, ready)
        else:
            _, filt, w_out_scale, producer, ready = entry
            if stream != producer:
                stream.wait_event(ready)
                filt.record_stream(stream)

        c_blocks_in = (cin + _FP32_BLOCK_C - 1) // _FP32_BLOCK_C
        c_blocks_out = (cout + _FP32_BLOCK_C - 1) // _FP32_BLOCK_C
        h_in = out_h if fuse_cache else height
        w_in = out_w if fuse_cache else width
        hist_arg = x if history is None else history
        nh_arg = x if next_history is None else next_history
        hist_frames = 0 if (not fuse_cache or history is None) else history.size(2)
        bias_arg = out if bias is None else bias
        res_view = residual.permute(0, 2, 3, 4, 1) if fuse_res else out
        grid_z = depth if reuse else out_d * 3

        max_strip_th = min(max_th, th_total)
        max_strip_rows = max_strip_th * tw if reuse else out_d * max_strip_th * tw
        packed_buf = x.new_empty((16, max_strip_rows, packed_c), dtype=torch.float16)
        for th0 in range(0, th_total, max_th):
            th_s = min(max_th, th_total - th0)
            rows = th_s * tw if reuse else out_d * th_s * tw
            packed = (
                packed_buf
                if rows == max_strip_rows
                else packed_buf.reshape(-1)[: 16 * rows * packed_c].view(
                    16, rows, packed_c
                )
            )
            _pack_f2_fp32[(th_s * tw * c_blocks_in, grid_z)](
                x,
                hist_arg,
                packed,
                nh_arg,
                amax,
                th0,
                th_s,
                depth,
                h_in,
                w_in,
                cin,
                fuse_cache,
                hist_frames,
                tw,
                reuse,
                _FP32_BLOCK_C,
                num_warps=2,
            )
            for frame in range(out_d if reuse else 1):
                window = (
                    packed[:, :, frame * cin : (frame + 3) * cin] if reuse else packed
                )
                products = torch.bmm(window, filt, out_dtype=torch.float32)
                dest = out[:, frame] if reuse else out
                res_arg = res_view[:, frame] if (fuse_res and reuse) else res_view
                _unpack_f2_fp32_epilogue[(rows * c_blocks_out,)](
                    products,
                    dest,
                    bias_arg,
                    res_arg,
                    amax,
                    w_out_scale,
                    th0,
                    th_s,
                    rows,
                    out_h,
                    out_w,
                    cout,
                    tw,
                    bias is not None,
                    fuse_res,
                    _FP32_BLOCK_C,
                    num_warps=2,
                )

    out = out.permute(0, 4, 1, 2, 3)
    if residual is not None and not fuse_res:
        out = out + residual
    return (out, next_history) if fuse_cache else out


def try_winograd_conv3d(
    x: torch.Tensor,
    weight: torch.Tensor,
    packed_weights: dict,
    *,
    fuse_cache: bool = False,
    history: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None:
    """Bare unit-stride 3x3x3 cross-correlation, or None for unsupported inputs.

    Supports a single channels-last BF16 volume. The caller selects the layers
    and owns the packed filters for the lifetime of the resident weight.
    With fuse_cache, x is the unpadded activation, the spatial pad is one and
    the temporal pad is two. Return the convolution and a compact two-frame
    history. Otherwise x is the existing padded channels-last input.
    """
    if x.ndim != 5 or weight.ndim != 5:
        return None
    _, cin, depth, height, width = x.shape
    if fuse_cache:
        depth, height, width = depth + 2, height + 2, width + 2
    cout = weight.size(0)
    if (
        x.size(0) != 1
        or min(cin, cout) < 1
        or min(depth, height, width) < 3
        or weight.shape[1:] != (cin, 3, 3, 3)
        or x.dtype not in (torch.bfloat16, torch.float32)
        or weight.dtype != x.dtype
        or torch.version.cuda is None
        or not x.is_cuda
        or weight.device != x.device
        or not x.is_contiguous(memory_format=torch.channels_last_3d)
        or not weight.is_contiguous(memory_format=torch.channels_last_3d)
        # A captured graph would keep using this packed address after a refit.
        or torch.cuda.is_current_stream_capturing()
        or (
            torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") != x.dtype
        )
    ):
        return None
    if (
        fuse_cache
        and history is not None
        and (
            history.ndim != 5
            or history.shape[:2] != x.shape[:2]
            or history.shape[3:] != x.shape[3:]
            or history.size(2) not in (1, 2)
            or history.device != x.device
            or history.dtype != x.dtype
            or not history.is_contiguous(memory_format=torch.channels_last_3d)
        )
    ):
        return None
    if x.dtype == torch.float32:
        return _try_winograd_conv3d_fp32(
            x,
            weight,
            packed_weights,
            fuse_cache=fuse_cache,
            history=history,
            bias=bias,
            residual=residual,
        )
    if bias is not None or residual is not None:
        return None
    out_d, out_h, out_w = depth - 2, height - 2, width - 2
    tile = 4 if out_h % 4 == 0 and out_w % 4 == 0 else 2
    reuse = depth == 6
    th, tw = triton.cdiv(out_h, tile), triton.cdiv(out_w, tile)
    modes = (tile + 2) ** 2
    rows = th * tw if reuse else out_d * th * tw
    packed_channels = (depth if reuse else 3) * cin
    # The transforms use signed 32-bit offsets. Fused packing launches the
    # temporal taps on the second CUDA grid dimension.
    max_elements = max(
        depth * height * width * cin,
        out_d * out_h * out_w * cout,
        modes * rows * max(packed_channels, cout),
    )
    if max_elements > 2**31 - 1 or (fuse_cache and out_d * 3 > 65535):
        return None
    # Both the fused input channel group and the flat output span use full blocks.
    block = gcd(128, cin, rows * cout)
    packed = x.new_empty((modes, rows, packed_channels), dtype=torch.float16)
    if fuse_cache:
        next_history = torch.empty(
            (1, cin, 2, out_h, out_w),
            device=x.device,
            dtype=x.dtype,
            memory_format=torch.channels_last_3d,
        )
        _cat_pad_winograd_pack[(th * tw * cin // block, depth if reuse else out_d * 3)](
            x,
            x if history is None else history,
            packed,
            next_history,
            depth,
            out_h,
            out_w,
            cin,
            0 if history is None else history.size(2),
            tile,
            reuse,
            block,
        )
    else:
        _pack[(packed.numel() // (modes * block),)](
            x, packed, depth, height, width, cin, tile, reuse, block
        )
    out = x.new_empty((1, out_d, out_h, out_w, cout))
    with torch.autocast("cuda", enabled=False):
        # Normal tensors expose in-place mutations through their version. The
        # loader invalidates inference tensors explicitly before weight updates.
        try:
            version = None if weight.is_inference() else weight._version
        except RuntimeError:
            # Layerwise reload can rebind an inference Parameter to normal
            # storage without giving the original Parameter a version counter.
            version = None
        signature = (id(weight), weight.data_ptr(), version)
        stream = torch.cuda.current_stream(weight.device)
        entry = packed_weights.get(tile)
        if entry is None or entry[0] != signature:
            filt = _pack_weight(weight, tile)
            ready = stream.record_event()
            packed_weights[tile] = (signature, filt, stream, ready)
        else:
            _, filt, producer, ready = entry
            if stream != producer:
                stream.wait_event(ready)
                filt.record_stream(stream)
        for frame in range(out_d if reuse else 1):
            window = packed[:, :, frame * cin : (frame + 3) * cin] if reuse else packed
            # F(2,3) uses an FP32 GEMM output. F(4,3) widens FP16 products
            # to FP32 at the inverse transform, as in the validated decoder.
            if tile == 2:
                products = torch.bmm(window, filt, out_dtype=torch.float32)
            else:
                products = torch.bmm(window, filt)
            dest = out[:, frame] if reuse else out
            _unpack[(rows * cout // block,)](
                products, dest, out_h, out_w, cout, rows, tile, block
            )
    out = out.permute(0, 4, 1, 2, 3)
    return (out, next_history) if fuse_cache else out
