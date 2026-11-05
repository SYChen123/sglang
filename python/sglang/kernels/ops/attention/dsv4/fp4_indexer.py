from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import aligned_new_empty
from sglang.kernels.ops.attention.deep_select import get_input_stride_alignment_bytes
from sglang.kernels.ops.quantization.fp4_fake_quant import FP4_AMAX_FLOOR
from sglang.kernels.ops.quantization.fp4_indexer_quant import (
    _ceil_ue8m0_exp,
    _fp4_e2m1_code_rne,
)

INDEX_HEAD_DIM = 128
# One index-K slot: 64 packed e2m1 bytes and four ue8m0 block exponents.
INDEX_K_PAYLOAD_BYTES = tl.constexpr(64)
INDEX_K_SCALE_BYTES = tl.constexpr(4)
INDEX_K_SLOT_BYTES = INDEX_K_PAYLOAD_BYTES.value + INDEX_K_SCALE_BYTES.value
# Paged decode batches up to this many rows split all rows' tiles evenly over the GPU;
# scores are bitwise identical to the per-row grid.
_PAGED_BALANCED_MAX_BATCH = 4096


@triton.jit(
    do_not_specialize=["length", "score_width", "score_row_stride", "block_row_stride"]
)
def _finish_prefill_indexer_topk_kernel(
    Indices,
    Slots,
    Tokens,
    Lengths,
    Raw,
    Pages,
    Scores,
    CandidateBlocks,
    length,
    score_width,
    score_row_stride,
    block_row_stride,
    K: tl.constexpr,
    IDX_ROW_STRIDE: tl.constexpr,
    IDX_COL_STRIDE: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    TOKEN_STRIDE: tl.constexpr,
    LENGTH_STRIDE: tl.constexpr,
    RAW_ROW_STRIDE: tl.constexpr,
    RAW_COL_STRIDE: tl.constexpr,
    PAGE_ROW_STRIDE: tl.constexpr,
    PAGE_COL_STRIDE: tl.constexpr,
    SCORE_COL_STRIDE: tl.constexpr,
    BLOCK_COL_STRIDE: tl.constexpr,
    CANDIDATE_BLOCK_SIZE: tl.constexpr,
    FILTER_SCORES: tl.constexpr,
    WRITE_PAGES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    idx = tl.load(
        Indices + row * IDX_ROW_STRIDE + col * IDX_COL_STRIDE, col < K, -1
    ).to(tl.int32)
    valid = idx >= 0
    if FILTER_SCORES:
        valid &= idx < score_width
        score = tl.load(
            Scores + row * score_row_stride + idx * SCORE_COL_STRIDE,
            valid,
            -float("inf"),
        )
        valid &= score > -float("inf")
        if CANDIDATE_BLOCK_SIZE:
            block_id = tl.load(
                CandidateBlocks
                + row * block_row_stride
                + (idx // CANDIDATE_BLOCK_SIZE) * BLOCK_COL_STRIDE,
                valid,
                -1,
            )
            valid &= block_id >= 0
            idx = block_id * CANDIDATE_BLOCK_SIZE + idx % CANDIDATE_BLOCK_SIZE
    token = tl.load(Tokens + row * TOKEN_STRIDE).to(tl.int64)
    visible = tl.minimum(tl.load(Lengths + row * LENGTH_STRIDE), length)
    # Compact columns are ordered by candidate list, so sort after remapping.
    idx = tl.sort(tl.where(valid, idx, length), descending=False)
    valid = (col < K) & (idx < visible)
    if WRITE_PAGES:
        slot = tl.load(Slots + tl.minimum(idx, length - 1) * SLOT_STRIDE, valid, -1)
        tl.store(
            Pages + token * PAGE_ROW_STRIDE + col * PAGE_COL_STRIDE,
            slot,
            col < K,
        )
    tl.store(
        Raw + token * RAW_ROW_STRIDE + col * RAW_COL_STRIDE,
        tl.where(valid, idx, -1),
        col < K,
    )


def finish_prefill_indexer_topk(
    indices: torch.Tensor,
    slots: torch.Tensor,
    tokens: torch.Tensor,
    lengths: torch.Tensor,
    raw_indices: torch.Tensor,
    page_indices: torch.Tensor | None,
    length: int,
    *,
    scores: torch.Tensor | None = None,
    candidate_blocks: torch.Tensor | None = None,
    candidate_block_size: int = 8,
) -> None:
    """Filter and remap selected columns, then write sorted positions and KV slots."""
    rows, k = indices.shape
    if not rows or not k:
        return
    score_row_stride, score_col_stride = (
        scores.stride() if scores is not None else (0, 0)
    )
    block_row_stride, block_col_stride = (
        candidate_blocks.stride() if candidate_blocks is not None else (0, 0)
    )
    _finish_prefill_indexer_topk_kernel[(rows,)](
        indices,
        slots,
        tokens,
        lengths,
        raw_indices,
        page_indices,
        scores,
        candidate_blocks,
        length,
        scores.shape[1] if scores is not None else 0,
        score_row_stride,
        block_row_stride,
        k,
        *indices.stride(),
        slots.stride(0),
        tokens.stride(0),
        lengths.stride(0),
        *raw_indices.stride(),
        *(page_indices.stride() if page_indices is not None else (0, 0)),
        score_col_stride,
        block_col_stride,
        candidate_block_size if candidate_blocks is not None else 0,
        scores is not None,
        page_indices is not None,
        triton.next_power_of_2(k),
        num_warps=4,
    )


@triton.jit
def _finish_paged_indexer_topk_kernel(
    Indices,
    Scores,
    Lengths,
    Requests,
    ReqTable,
    Pages,
    Raw,
    BATCH: tl.constexpr,
    K: tl.constexpr,
    WIDTH: tl.constexpr,
    OUT_WIDTH: tl.constexpr,
    IDX_STRIDE: tl.constexpr,
    SCORE_STRIDE: tl.constexpr,
    TABLE_STRIDE: tl.constexpr,
    PAGE_STRIDE: tl.constexpr,
    RAW_STRIDE: tl.constexpr,
    RATIO: tl.constexpr,
    MASK_SCORES: tl.constexpr,
    WRITE_RAW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    idx = tl.load(Indices + row * IDX_STRIDE + col, (row < BATCH) & (col < K), WIDTH)
    if MASK_SCORES:
        valid = (row < BATCH) & (col < K) & (idx >= 0) & (idx < WIDTH)
        score = tl.load(Scores + row * SCORE_STRIDE + idx, valid, -float("inf"))
        idx = tl.where(valid & (score > -float("inf")), idx, WIDTH)
    idx = tl.sort(tl.where(idx >= 0, idx, WIDTH), descending=False)
    length = tl.load(Lengths + row, row < BATCH, 0)
    req = tl.load(Requests + row, row < BATCH, 0)
    valid = (row < BATCH) & (col < K) & (idx < length)
    slot = tl.load(
        ReqTable + req.to(tl.int64) * TABLE_STRIDE + idx.to(tl.int64) * RATIO,
        valid,
        0,
    )
    tl.store(
        Pages + row * PAGE_STRIDE + col,
        tl.where(valid, slot.to(tl.int64) // RATIO, -1),
        col < OUT_WIDTH,
    )
    if WRITE_RAW:
        tl.store(
            Raw + row * RAW_STRIDE + col, tl.where(valid, idx, -1), col < OUT_WIDTH
        )


def finish_paged_indexer_topk(
    indices: torch.Tensor,
    scores: torch.Tensor,
    lengths: torch.Tensor,
    req: torch.Tensor,
    req_table: torch.Tensor,
    page_indices: torch.Tensor,
    raw_indices: torch.Tensor | None,
    ratio: int,
    mask_scores: bool,
) -> None:
    """Sort selected positions and map them to compressed KV slots.

    Candidate consumers discard selected masked scores, including top-k underfill.
    The entire output (including padded rows/columns) is written, with -1 padding.
    """
    if not page_indices.shape[0]:
        return
    _finish_paged_indexer_topk_kernel[(page_indices.shape[0],)](
        indices,
        scores,
        lengths,
        req,
        req_table,
        page_indices,
        raw_indices,
        lengths.numel(),
        indices.shape[1],
        scores.shape[1],
        page_indices.shape[1],
        indices.stride(0),
        scores.stride(0),
        req_table.stride(0),
        page_indices.stride(0),
        raw_indices.stride(0) if raw_indices is not None else 0,
        ratio,
        mask_scores,
        raw_indices is not None,
        triton.next_power_of_2(max(page_indices.shape[1], indices.shape[1])),
        num_warps=4,
    )


@triton.jit
def _flat_selection_slots_kernel(
    Raw,
    Starts,
    Slots,
    Pages,
    K: tl.constexpr,
    RAW_STRIDE: tl.constexpr,
    PAGE_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    raw = tl.load(Raw + row * RAW_STRIDE + col, col < K, -1)
    chosen = raw >= 0
    slot = tl.load(Slots + (raw + tl.load(Starts + row)), chosen, -1)
    tl.store(Pages + row * PAGE_STRIDE + col, slot.to(tl.int32), col < K)


def flat_selection_slots(
    raw_indices: torch.Tensor,
    request_starts: torch.Tensor,
    slots: torch.Tensor,
    page_indices: torch.Tensor,
) -> None:
    """``page_indices[r, j] = slots[request_starts[r] + raw_indices[r, j]]``, or -1
    where the request-local position ``raw_indices[r, j]`` is negative."""
    rows, k = raw_indices.shape
    if not rows or not k:
        return
    assert raw_indices.dtype == torch.int32 and raw_indices.stride(1) == 1
    assert request_starts.shape == (rows,) and request_starts.is_contiguous()
    assert slots.ndim == 1 and slots.is_contiguous()
    assert page_indices.shape[0] >= rows and page_indices.shape[1] >= k
    assert page_indices.dtype == torch.int32 and page_indices.stride(1) == 1
    _flat_selection_slots_kernel[(rows,)](
        raw_indices,
        request_starts,
        slots,
        page_indices,
        k,
        raw_indices.stride(0),
        page_indices.stride(0),
        triton.next_power_of_2(k),
        num_warps=4,
    )


@triton.jit
def _index_k_rope_pack_kernel(
    X,
    F,
    Pos,
    Payload,
    Scale,
    Cache,
    Loc,
    F_STRIDE: tl.constexpr,
    HEADS: tl.constexpr,
    RD: tl.constexpr,
    INDEXED: tl.constexpr,
    STORE_CACHE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    CACHE_STRIDE: tl.constexpr,
    AMAX_FLOOR: tl.constexpr,
):
    row = tl.program_id(0)
    token = row // HEADS
    frow = tl.load(Pos + token) if INDEXED else token
    offsets = tl.arange(0, 128)
    value = tl.load(X + row * 128 + offsets).to(tl.float32)
    tail = offsets >= 128 - RD
    pair = (offsets - (128 - RD)) // 2
    imaginary = (offsets % 2) == 1
    real = tl.load(X + row * 128 + 128 - RD + 2 * pair, tail, 0).to(tl.float32)
    imag = tl.load(X + row * 128 + 128 - RD + 2 * pair + 1, tail, 0).to(tl.float32)
    fr = tl.load(F + frow * F_STRIDE + 2 * pair, tail, 1.0)
    fi = tl.load(F + frow * F_STRIDE + 2 * pair + 1, tail, 0.0)
    rotated = tl.where(imaginary, real * fi + imag * fr, real * fr - imag * fi)
    value = tl.where(tail, rotated.to(tl.bfloat16).to(tl.float32), value)

    blocks = tl.reshape(value, (4, 32))
    amax = tl.maximum(tl.max(tl.abs(blocks), 1), AMAX_FLOOR) * (1.0 / 6.0)
    bits = amax.to(tl.int32, bitcast=True)
    exponent = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    fake_scale = (exponent << 23).to(tl.float32, bitcast=True)
    scaled = tl.minimum(tl.maximum(blocks / fake_scale[:, None], -6.0), 6.0)
    magnitude = tl.abs(scaled)
    step = tl.where(magnitude < 2.0, 0.5, tl.where(magnitude < 4.0, 1.0, 2.0))
    sign = tl.where(scaled > 0, 1.0, tl.where(scaled < 0, -1.0, 0.0))
    rounded = libdevice.rint(magnitude / step) * step * sign
    # Preserve the BF16 intermediate before recomputing the indexer scale.
    dequantized = (rounded * fake_scale[:, None]).to(tl.bfloat16).to(tl.float32)
    pack_amax = tl.max(tl.abs(dequantized), 1)
    pack_exponent = _ceil_ue8m0_exp(tl.maximum(pack_amax / 6.0, 1.0e-4))
    pack_scale = (pack_exponent << 23).to(tl.float32, bitcast=True)
    codes = _fp4_e2m1_code_rne(dequantized / pack_scale[:, None])
    low, high = tl.split(tl.reshape(codes, (64, 2)))
    payload = low | (high << 4)
    sf = tl.sum(pack_exponent.to(tl.uint32) << (tl.arange(0, 4) * 8), 0)
    byte_offsets = tl.arange(0, 64)
    if STORE_CACHE:
        location = tl.load(Loc + token)
        page = location // PAGE_SIZE
        slot = location % PAGE_SIZE
        tl.store(Cache + page * CACHE_STRIDE + slot * 64 + byte_offsets, payload)
        scale_bytes = (sf >> (tl.arange(0, 4) * 8)) & 0xFF
        tl.store(
            Cache + page * CACHE_STRIDE + PAGE_SIZE * 64 + slot * 4 + tl.arange(0, 4),
            scale_bytes,
        )
    else:
        tl.store(Payload + row * 64 + byte_offsets, payload)
        tl.store(Scale + row, sf)


def index_k_rope_pack(
    x: torch.Tensor,
    freqs: torch.Tensor,
    rope_dim: int,
    *,
    positions: torch.Tensor | None = None,
    cache: torch.Tensor | None = None,
    loc: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """RoPE, fake fp4 quantization and the indexer pack in one launch: packed
    ``[T*heads, 64]`` / ``[T*heads]`` when ``cache`` is None, else the paged index-K
    cache write. Without positions, freqs is already gathered per token; otherwise
    the kernel reads freqs[positions] directly, removing the gather launch.

    Both quantization stages stay: the indexer packer has a different scale floor
    from fake_quant_fp4, so packing the first stage directly is not equivalent.
    """
    assert x.dtype == torch.bfloat16 and x.shape[-1] == 128
    assert 0 <= rope_dim <= 128 and rope_dim % 2 == 0
    x = x.contiguous()
    rows = x.numel() // 128
    heads = x[0].numel() // 128 if x.shape[0] else 1
    f = torch.view_as_real(freqs.contiguous())
    if cache is None:
        payload = torch.empty((rows, 64), dtype=torch.int8, device=x.device)
        scale = torch.empty((rows,), dtype=torch.int32, device=x.device)
        page_size = cache_stride = 0
    else:
        assert heads == 1 and loc is not None and loc.numel() == rows
        assert cache.ndim == 2 and cache.shape[1] % INDEX_K_SLOT_BYTES == 0
        payload = scale = None
        page_size, cache_stride = cache.shape[1] // INDEX_K_SLOT_BYTES, cache.stride(0)
    if rows:
        _index_k_rope_pack_kernel[(rows,)](
            x,
            f,
            positions,
            payload,
            scale,
            cache,
            loc,
            F_STRIDE=f.stride(0),
            HEADS=heads,
            RD=rope_dim,
            INDEXED=positions is not None,
            STORE_CACHE=cache is not None,
            PAGE_SIZE=page_size,
            CACHE_STRIDE=cache_stride,
            AMAX_FLOOR=FP4_AMAX_FLOOR,
            num_warps=4,
        )
    return (payload, scale) if cache is None else None


@triton.jit
def _e2m1_decode(code):
    # code: uint 0..15 -> e2m1 value. exp = bits 2..1, mantissa = bit 0, sign = bit 3.
    e = (code >> 1) & 3
    m = (code & 1).to(tl.float32)
    sub = m * 0.5
    nor = (1.0 + m * 0.5) * tl.exp2((e - 1).to(tl.float32))
    v = tl.where(e == 0, sub, nor)
    return tl.where((code >> 3) == 1, -v, v)


@triton.jit
def _prepare_fp8_index_query(
    q_ptr,
    b,
    stride_qb,
    stride_qh,
    H: tl.constexpr,
    D: tl.constexpr,
    PAIR_QUERIES: tl.constexpr = False,
):
    # Hopper WGMMA needs M >= 64. Keeping M=32 makes Triton select an
    # FP16 MMA even when the source tensors have FP8 dtype.
    offs_h = tl.arange(0, max(H, 64))
    offs_d = tl.arange(0, D)
    if PAIR_QUERIES:
        rows = b + offs_h // H
        heads = offs_h % H
        q = tl.load(
            q_ptr
            + rows[:, None] * stride_qb
            + heads[:, None] * stride_qh
            + offs_d[None, :]
        )
    else:
        q = tl.load(
            q_ptr + b * stride_qb + offs_h[:, None] * stride_qh + offs_d[None, :],
            mask=offs_h[:, None] < H,
            other=0,
        )
    q_fp8 = q.to(tl.float8e4nv)
    bad = (q_fp8.to(q.dtype) != q).to(tl.int32)
    if PAIR_QUERIES:
        exact = tl.max(tl.max(tl.reshape(bad, (2, H, D)), 2), 1) == 0
    else:
        exact = tl.sum(tl.sum(bad, 0), 0) == 0
    return q_fp8, exact


@triton.jit
def _load_fp4_index_keys(
    table_ptr, slot, valid, page_size, row_stride, HALF_D: tl.constexpr
):
    offs_i = tl.arange(0, HALF_D)
    page = slot // page_size
    off = slot % page_size
    row_base = page * row_stride
    # K payload: [BLOCK_L, HALF_D] uint8
    pay = tl.load(
        table_ptr
        + row_base[:, None]
        + off[:, None] * INDEX_K_PAYLOAD_BYTES
        + offs_i[None, :],
        mask=valid[:, None],
        other=0,
    )
    # e8m0 block scales: element j uses block j // 32 -> byte i uses block i // 16.
    sc_idx = offs_i // 16
    exps = tl.load(
        table_ptr
        + row_base[:, None]
        + page_size * INDEX_K_PAYLOAD_BYTES
        + off[:, None] * INDEX_K_SCALE_BYTES
        + sc_idx[None, :],
        mask=valid[:, None],
        other=127,
    )
    return pay, exps


@triton.jit
def _expand_fp8_index_keys(pay, exps):
    # Applying a UE8M0 scale to a normal E4M3 value is an exponent adjustment.
    code = tl.interleave(pay & 0x0F, pay >> 4)
    e = (code >> 1) & 3
    m = code & 1
    bits = tl.where(e == 0, 0x30, ((e + 6) << 3) | (m << 2)).to(tl.int32)
    bits += (tl.interleave(exps, exps).to(tl.int32) - 127) * 8
    bits = tl.where((code & 7) == 0, 0, bits) | ((code & 8).to(tl.int32) << 4)
    return bits.to(tl.uint8).to(tl.float8e4nv, bitcast=True)


@triton.jit
def _load_compact_fp8_keys(table, slot, valid, page_size, row_stride):
    page = slot // page_size
    off = slot % page_size
    base = page * row_stride
    i = tl.arange(0, 64)
    pay = tl.load(
        table + base[:, None] + off[:, None] * 64 + i[None, :], valid[:, None], 0
    )
    # The four UE8M0 bytes form one aligned word. Check the scale range before
    # broadcasting the exponents over the 128 FP4 values.
    scale = (table + base + page_size * 64 + off * 4).to(tl.pointer_type(tl.uint32))
    packed_scale = tl.load(scale, valid, 0x7F7F7F7F)
    exps = (packed_scale[:, None] >> (tl.arange(0, 4)[None, :] * 8)) & 255
    bad = tl.max(((exps < 122) | (exps > 133)).to(tl.int32), 1) != 0
    code = tl.interleave(pay & 15, pay >> 4)
    d = tl.arange(0, 128)
    exponent = ((packed_scale[:, None] >> ((d[None, :] // 32) * 8)) & 255).to(tl.int32)
    mag = (code & 7).to(tl.int32)
    bits = 0x30 + mag * 4 - tl.where(mag == 1, 4, 0) + (exponent - 127) * 8
    bits = tl.where(mag != 0, bits, 0) | ((code & 8).to(tl.int32) << 4)
    return bits.to(tl.uint8).to(tl.float8e4nv, bitcast=True), bad


@triton.jit
def _first_key_requiring_bf16(exps):
    bad_key = tl.max(((exps < 122) | (exps > 133)).to(tl.int32), 1) != 0
    return tl.min(tl.where(bad_key, tl.arange(0, exps.shape[0]), 0x7FFFFFFF), 0)


@triton.jit
def _fp8_index_dot(q_fp8, k_fp8):
    # Promote after each K=32 scale group. Zero selects FP16 emulation in Triton.
    return tl.dot(
        q_fp8, tl.trans(k_fp8), out_dtype=tl.float32, max_num_imprecise_acc=32
    )


@triton.jit
def _reduce_index_logits(
    acc, w_ptr, b, stride_wb, H: tl.constexpr, PAIR_QUERIES: tl.constexpr
):
    offs_h = tl.arange(0, acc.shape[0])
    s = acc.to(tl.bfloat16).to(tl.float32)
    s = tl.maximum(s, 0.0)
    if PAIR_QUERIES:
        w = tl.load(w_ptr + (b + offs_h // H) * stride_wb + offs_h % H).to(tl.float32)
    else:
        w = tl.load(w_ptr + b * stride_wb + offs_h, mask=offs_h < H, other=0).to(
            tl.float32
        )
    s = (s * w[:, None]).to(tl.bfloat16).to(tl.float32)
    if PAIR_QUERIES:
        logit = tl.sum(tl.reshape(s, (2, H, acc.shape[1])), axis=1)
    else:
        logit = tl.sum(s, axis=0)
    return logit.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _fp4_index_logits_tile(
    q_ptr,
    w_ptr,
    table_ptr,
    b,
    slot,
    valid,
    page_size,
    row_stride,
    stride_qb,
    stride_qh,
    stride_wb,
    H: tl.constexpr,
    HALF_D: tl.constexpr,
    USE_FP8: tl.constexpr,
    q_fp8,
    exact_q,
):
    pay, exps = _load_fp4_index_keys(
        table_ptr, slot, valid, page_size, row_stride, HALF_D
    )
    if USE_FP8:
        k_fp8 = _expand_fp8_index_keys(pay, exps)
        # These scales keep every nonzero E2M1 level normal and finite in
        # E4M3. Subnormal scales go through the BF16 repair pass as well.
        exact_k = tl.min(tl.min(exps, 0), 0) >= 122
        exact_k = exact_k & (tl.max(tl.max(exps, 0), 0) <= 133)
        needs_repair = ~(exact_q & exact_k)
        acc = _fp8_index_dot(q_fp8, k_fp8)
    else:
        offs_h = tl.arange(0, H)
        offs_i = tl.arange(0, HALF_D)
        low = _e2m1_decode(pay & 0x0F)
        high = _e2m1_decode((pay >> 4) & 0x0F)
        scale = tl.exp2(exps.to(tl.float32) - 127.0)
        k_low = (low * scale).to(tl.bfloat16)
        k_high = (high * scale).to(tl.bfloat16)
        q_even = tl.load(
            q_ptr + b * stride_qb + offs_h[:, None] * stride_qh + 2 * offs_i[None, :]
        )
        q_odd = tl.load(
            q_ptr
            + b * stride_qb
            + offs_h[:, None] * stride_qh
            + 2 * offs_i[None, :]
            + 1
        )
        needs_repair = False
        acc = tl.dot(q_even, tl.trans(k_low))
        acc += tl.dot(q_odd, tl.trans(k_high))
    logit = _reduce_index_logits(acc, w_ptr, b, stride_wb, H, False)
    logit = tl.where(valid, logit, float("-inf"))
    return logit, needs_repair


@triton.jit
def _fp4_index_logits_kernel(
    q_ptr,  # [B, H, D] bf16, fq4 queries (already rope'd)
    w_ptr,  # [B, H] bf16 head weights (softmax scale folded in)
    slots_ptr,  # [B, L] int64 pool slots per (request, compressed position)
    lens_ptr,  # [B] int64 visible compressed positions per request
    table_ptr,  # [num_pages, page_size * 64 + page_size * 4] uint8
    out_ptr,  # [B, L] fp32 logits, -inf beyond lens
    repair_ptr,  # [B, ceil(L / BLOCK_L)] flags, consumed before top-k
    L,
    page_size,
    row_stride,
    stride_qb,
    stride_qh,
    stride_wb,
    H: tl.constexpr,
    HALF_D: tl.constexpr,  # D // 2 == 64 nibble-pairs per row
    BLOCK_L: tl.constexpr,
    USE_FP8: tl.constexpr,
    REPAIR_FP8: tl.constexpr,
):
    # The caller returns for L == 0 and makes q contiguous. Exclude singleton
    # heads, whose stride is not constrained by PyTorch contiguity.
    tl.assume(L > 0)
    if H > 1:
        tl.assume(stride_qh == HALF_D * 2)
    b = tl.program_id(0)
    lb = tl.program_id(1)
    offs_l = lb * BLOCK_L + tl.arange(0, BLOCK_L)
    n_vis = tl.load(lens_ptr + b)
    if USE_FP8:
        q_fp8, exact_q = _prepare_fp8_index_query(
            q_ptr, b, stride_qb, stride_qh, H, HALF_D * 2
        )
    else:
        q_fp8, exact_q = None, True
    # Graph replay keeps the capacity-sized grid even for short live contexts.
    # Skip whole invisible tiles using the current device-side length; masking
    # only the K loads would still run dequantization, dot products and reduction.
    if lb * BLOCK_L >= n_vis:
        tl.store(out_ptr + b * L + offs_l, float("-inf"), mask=offs_l < L)
    elif not REPAIR_FP8 or tl.load(repair_ptr + b * tl.cdiv(L, BLOCK_L) + lb) != 0:
        valid = offs_l < tl.minimum(n_vis, L)
        slot = tl.load(slots_ptr + b * L + offs_l, mask=offs_l < L, other=0).to(
            tl.int64
        )
        logit, needs_repair = _fp4_index_logits_tile(
            q_ptr,
            w_ptr,
            table_ptr,
            b,
            slot,
            valid,
            page_size,
            row_stride,
            stride_qb,
            stride_qh,
            stride_wb,
            H,
            HALF_D,
            USE_FP8,
            q_fp8,
            exact_q,
        )
        if USE_FP8:
            tl.store(repair_ptr + b * tl.cdiv(L, BLOCK_L) + lb, needs_repair)
        tl.store(out_ptr + b * L + offs_l, logit, mask=offs_l < L)


def fp4_index_logits_decode(
    q: torch.Tensor,
    weights: torch.Tensor,
    slots: torch.Tensor,
    lens: torch.Tensor,
    table: torch.Tensor,
    page_size: int,
    *,
    use_fp8: bool = False,
) -> torch.Tensor:
    """Decode index logits from the fp4 index-K pool. q [B, H, 128] bf16, weights
    [B, H], slots [B, L] int64, lens [B] int64, table = the layer's index-K page
    buffer (uint8, 2D). Returns [B, L] fp32 logits, -inf at positions >= lens,
    rounded as the torch reference does."""
    assert q.dtype == torch.bfloat16 and q.shape[-1] == INDEX_HEAD_DIM
    B, H, _ = q.shape
    L = slots.shape[1]
    assert table.dtype == torch.uint8 and table.dim() == 2
    q = q.contiguous()
    weights = weights.to(torch.bfloat16).contiguous()
    slots = slots.contiguous()
    out = torch.empty((B, L), dtype=torch.float32, device=q.device)
    if L == 0:
        return out
    BLOCK_L = 64
    repair = (
        torch.empty((B, triton.cdiv(L, BLOCK_L)), dtype=torch.uint8, device=q.device)
        if use_fp8
        else None
    )
    grid = (B, triton.cdiv(L, BLOCK_L))
    lengths = lens.to(torch.int64).contiguous()
    for repair_pass in range(2 if use_fp8 else 1):
        _fp4_index_logits_kernel[grid](
            q,
            weights,
            slots,
            lengths,
            table,
            out,
            repair,
            L,
            page_size,
            table.stride(0),
            q.stride(0),
            q.stride(1),
            weights.stride(0),
            H=H,
            HALF_D=INDEX_HEAD_DIM // 2,
            BLOCK_L=BLOCK_L,
            USE_FP8=use_fp8 and not repair_pass,
            REPAIR_FP8=bool(repair_pass),
            num_warps=4,
        )
    return out


@triton.jit
def _store_paired_index_logits(
    logits,
    needs_repair,
    rows,
    lens,
    cols,
    tile,
    out,
    block_scores,
    repair,
    L,
    out_stride,
    block_scores_stride,
    BLOCK_L: tl.constexpr,
    CANDIDATE_BLOCK_SIZE: tl.constexpr,
    WRITE_BLOCK_SCORES: tl.constexpr,
):
    logits = tl.where(cols[None, :] < lens[:, None], logits, float("-inf"))
    tl.store(
        out + rows[:, None] * out_stride + cols[None, :], logits, cols[None, :] < L
    )
    tl.store(repair + rows * tl.cdiv(L, BLOCK_L) + tile, needs_repair)
    if WRITE_BLOCK_SCORES:
        blocks_per_tile: tl.constexpr = BLOCK_L // CANDIDATE_BLOCK_SIZE
        maxima = tl.max(
            tl.reshape(logits, (2, blocks_per_tile, CANDIDATE_BLOCK_SIZE)), 2
        )
        blocks = tile * blocks_per_tile + tl.arange(0, blocks_per_tile)
        latest = (lens[:, None] > 0) & (
            blocks[None, :] == (lens[:, None] - 1) // CANDIDATE_BLOCK_SIZE
        )
        tl.store(
            block_scores + rows[:, None] * block_scores_stride + blocks[None, :],
            tl.where(latest, float("inf"), maxima),
            blocks[None, :] < tl.cdiv(L, CANDIDATE_BLOCK_SIZE),
        )


@triton.jit
def _store_single_index_logits(
    logit,
    row,
    lens,
    cols,
    tile,
    out,
    block_scores,
    L,
    out_stride,
    block_scores_stride,
    BLOCK_L: tl.constexpr,
    CANDIDATE_BLOCK_SIZE: tl.constexpr,
    WRITE_BLOCK_SCORES: tl.constexpr,
):
    tl.store(out + row * out_stride + cols, logit, mask=cols < L)
    if WRITE_BLOCK_SCORES:
        blocks_per_tile: tl.constexpr = BLOCK_L // CANDIDATE_BLOCK_SIZE
        maxima = tl.max(tl.reshape(logit, (blocks_per_tile, CANDIDATE_BLOCK_SIZE)), 1)
        blocks = tile * blocks_per_tile + tl.arange(0, blocks_per_tile)
        latest = (lens > 0) & (blocks == (lens - 1) // CANDIDATE_BLOCK_SIZE)
        tl.store(
            block_scores + row * block_scores_stride + blocks,
            tl.where(latest, float("inf"), maxima),
            blocks < tl.cdiv(L, CANDIDATE_BLOCK_SIZE),
        )


@triton.jit
def _fp4_index_logits_paged_kernel(
    q_ptr,
    w_ptr,
    req_ptr,
    req_table_ptr,
    lens_ptr,
    table_ptr,
    mask_ptr,
    out_ptr,
    blocks_ptr,
    block_scores_ptr,
    repair_ptr,
    L,
    page_size,
    row_stride,
    req_stride,
    mask_stride,
    out_stride,
    blocks_stride,
    block_scores_stride,
    stride_qb,
    stride_qh,
    stride_wb,
    H: tl.constexpr,
    HALF_D: tl.constexpr,
    RATIO: tl.constexpr,
    HAS_MASK: tl.constexpr,
    USE_CANDIDATES: tl.constexpr,
    CANDIDATE_BLOCK_SIZE: tl.constexpr,
    WRITE_BLOCK_SCORES: tl.constexpr,
    BLOCK_L: tl.constexpr,
    USE_FP8: tl.constexpr,
    REPAIR_FP8: tl.constexpr,
    COMPACT_PACKED_K: tl.constexpr = False,
):
    b = tl.program_id(0)
    n_vis = tl.minimum(tl.load(lens_ptr + b), L)
    req = tl.load(req_ptr + b).to(tl.int64)
    if USE_FP8:
        q_fp8, exact_q = _prepare_fp8_index_query(
            q_ptr, b, stride_qb, stride_qh, H, HALF_D * 2
        )
    else:
        q_fp8, exact_q = None, True
    for tile in range(tl.program_id(1), tl.cdiv(n_vis, BLOCK_L), tl.num_programs(1)):
        do_tile = True
        if REPAIR_FP8:
            do_tile = tl.load(repair_ptr + b * tl.cdiv(L, BLOCK_L) + tile) != 0
        if do_tile:
            offs_l = tile * BLOCK_L + tl.arange(0, BLOCK_L)
            valid = offs_l < n_vis
            if HAS_MASK:
                valid = valid & tl.load(
                    mask_ptr + b * mask_stride + offs_l,
                    mask=offs_l < n_vis,
                    other=False,
                )
            logical = offs_l
            if USE_CANDIDATES:
                block = tl.load(
                    blocks_ptr + b * blocks_stride + offs_l // CANDIDATE_BLOCK_SIZE,
                    mask=valid,
                    other=0,
                )
                logical = block * CANDIDATE_BLOCK_SIZE + offs_l % CANDIDATE_BLOCK_SIZE
            slot = (
                tl.load(
                    req_table_ptr + req * req_stride + logical * RATIO,
                    mask=valid,
                    other=0,
                ).to(tl.int64)
                // RATIO
            )
            if COMPACT_PACKED_K:
                k8, bad_key = _load_compact_fp8_keys(
                    table_ptr, slot, valid, page_size, row_stride
                )
                score = _reduce_index_logits(
                    _fp8_index_dot(q_fp8, k8), w_ptr, b, stride_wb, H, False
                )
                logit = tl.where(valid, score, float("-inf"))
                needs_repair = ~exact_q | (tl.max(bad_key.to(tl.int32), 0) != 0)
            else:
                logit, needs_repair = _fp4_index_logits_tile(
                    q_ptr,
                    w_ptr,
                    table_ptr,
                    b,
                    slot,
                    valid,
                    page_size,
                    row_stride,
                    stride_qb,
                    stride_qh,
                    stride_wb,
                    H,
                    HALF_D,
                    USE_FP8,
                    q_fp8,
                    exact_q,
                )
            if USE_FP8:
                tl.store(repair_ptr + b * tl.cdiv(L, BLOCK_L) + tile, needs_repair)
            _store_single_index_logits(
                logit,
                b,
                n_vis,
                offs_l,
                tile,
                out_ptr,
                block_scores_ptr,
                L,
                out_stride,
                block_scores_stride,
                BLOCK_L,
                CANDIDATE_BLOCK_SIZE,
                WRITE_BLOCK_SCORES,
            )


@triton.jit
def _score_paired_fp8_tile(
    q_fp8,
    exact_q,
    k_fp8,
    first_bad,
    weights,
    row,
    rows,
    lens,
    cols,
    tile,
    out,
    block_scores,
    repair,
    L,
    stride_wb,
    out_stride,
    block_scores_stride,
    BLOCK_L: tl.constexpr,
    CANDIDATE_BLOCK_SIZE: tl.constexpr,
    WRITE_BLOCK_SCORES: tl.constexpr,
):
    acc = _fp8_index_dot(q_fp8, k_fp8)
    logits = _reduce_index_logits(acc, weights, row, stride_wb, 32, True)
    needs_repair = ~exact_q | (first_bad < lens - tile * BLOCK_L)
    _store_paired_index_logits(
        logits,
        needs_repair,
        rows,
        lens,
        cols,
        tile,
        out,
        block_scores,
        repair,
        L,
        out_stride,
        block_scores_stride,
        BLOCK_L,
        CANDIDATE_BLOCK_SIZE,
        WRITE_BLOCK_SCORES,
    )


@triton.jit
def _fp8_index_logits_grouped_kernel(
    q,
    weights,
    req_rows,
    req_table,
    lengths,
    table,
    out,
    block_scores,
    repair,
    L,
    page_size,
    cache_stride,
    req_stride,
    out_stride,
    block_scores_stride,
    stride_qb,
    stride_qh,
    stride_wb,
    RATIO: tl.constexpr,
    BLOCK_L: tl.constexpr,
    CANDIDATE_BLOCK_SIZE: tl.constexpr,
    WRITE_BLOCK_SCORES: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    GROUP_LANES: tl.constexpr,
):
    start = tl.program_id(0) * GROUP_SIZE
    request = tl.load(req_rows + start).to(tl.int64)
    if GROUP_SIZE == 2:
        # A fixed pair reuses its prepared Q and visibility across all K tiles.
        pair_rows = start + tl.arange(0, 2)
        pair_lens = tl.minimum(tl.load(lengths + pair_rows), L)
        n_vis = tl.max(pair_lens, 0)
        pair_q, pair_exact = _prepare_fp8_index_query(
            q, start, stride_qb, stride_qh, 32, 128, True
        )
    else:
        row_offsets = tl.arange(0, GROUP_LANES)
        n_vis = tl.minimum(
            tl.max(
                tl.load(lengths + start + row_offsets, row_offsets < GROUP_SIZE, 0), 0
            ),
            L,
        )
    for tile in range(tl.program_id(1), tl.cdiv(n_vis, BLOCK_L), tl.num_programs(1)):
        cols = tile * BLOCK_L + tl.arange(0, BLOCK_L)
        valid = cols < n_vis
        slot = (
            tl.load(req_table + request * req_stride + cols * RATIO, valid, 0).to(
                tl.int64
            )
            // RATIO
        )
        payload, exps = _load_fp4_index_keys(
            table, slot, valid, page_size, cache_stride, 64
        )
        k_fp8 = _expand_fp8_index_keys(payload, exps)
        first_bad = _first_key_requiring_bf16(exps)
        if GROUP_SIZE == 2:
            _score_paired_fp8_tile(
                pair_q,
                pair_exact,
                k_fp8,
                first_bad,
                weights,
                start,
                pair_rows,
                pair_lens,
                cols,
                tile,
                out,
                block_scores,
                repair,
                L,
                stride_wb,
                out_stride,
                block_scores_stride,
                BLOCK_L,
                CANDIDATE_BLOCK_SIZE,
                WRITE_BLOCK_SCORES,
            )
        else:
            # Keep one K tile live while scoring and writing one pair at a time.
            for pair in tl.range(0, GROUP_SIZE // 2, loop_unroll_factor=1):
                row = start + pair * 2
                rows = row + tl.arange(0, 2)
                lens = tl.minimum(tl.load(lengths + rows), L)
                q_fp8, exact_q = _prepare_fp8_index_query(
                    q, row, stride_qb, stride_qh, 32, 128, True
                )
                _score_paired_fp8_tile(
                    q_fp8,
                    exact_q,
                    k_fp8,
                    first_bad,
                    weights,
                    row,
                    rows,
                    lens,
                    cols,
                    tile,
                    out,
                    block_scores,
                    repair,
                    L,
                    stride_wb,
                    out_stride,
                    block_scores_stride,
                    BLOCK_L,
                    CANDIDATE_BLOCK_SIZE,
                    WRITE_BLOCK_SCORES,
                )
            if GROUP_SIZE % 2:
                row = start + GROUP_SIZE - 1
                lens = tl.minimum(tl.load(lengths + row), L)
                q_fp8, exact_q = _prepare_fp8_index_query(
                    q, row, stride_qb, stride_qh, 32, 128
                )
                acc = _fp8_index_dot(q_fp8, k_fp8)
                logits = _reduce_index_logits(acc, weights, row, stride_wb, 32, False)
                logits = tl.where(cols < lens, logits, float("-inf"))
                needs_repair = ~exact_q | (first_bad < lens - tile * BLOCK_L)
                tl.store(repair + row * tl.cdiv(L, BLOCK_L) + tile, needs_repair)
                _store_single_index_logits(
                    logits,
                    row,
                    lens,
                    cols,
                    tile,
                    out,
                    block_scores,
                    L,
                    out_stride,
                    block_scores_stride,
                    BLOCK_L,
                    CANDIDATE_BLOCK_SIZE,
                    WRITE_BLOCK_SCORES,
                )


def fp4_index_logits_paged(
    q: torch.Tensor,
    weights: torch.Tensor,
    req: torch.Tensor,
    req_table: torch.Tensor,
    lens: torch.Tensor,
    table: torch.Tensor,
    page_size: int,
    max_len: int,
    ratio: int,
    candidate_mask: torch.Tensor | None = None,
    *,
    rows_per_request: int = 1,
    candidate_blocks: torch.Tensor | None = None,
    candidate_block_size: int = 8,
    return_block_scores: bool = False,
    use_fp8: bool = False,
    k_reuse_group_size: int = 1,
    verify_tokens_per_request: int = 0,
    pack_candidate_keys: bool = True,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Score visible compressed positions directly from the request table.

    The output has graph-stable capacity, but only the first ``lens[b]`` values
    are initialized. Consumers must use the current device-side lengths.
    The FP4 decoding and BF16 rounding are shared with the dense-slot path.
    Groups wider than one must contain consecutive rows of the same request.
    ``use_fp8`` fuses E4M3 conversion with a K=128 dot on Hopper. A separate
    BF16 repair pass overwrites tiles with non-representable inputs before
    returning, keeping the uncommon fallback out of the fast kernel's registers.
    ``k_reuse_group_size`` is 1 for independent rows, 2 for same-request pairs,
    and -1 for complete request-major groups of ``verify_tokens_per_request`` rows.
    """
    assert q.dtype == torch.bfloat16 and q.shape[-1] == INDEX_HEAD_DIM
    assert table.dtype == torch.uint8 and table.ndim == 2
    assert ratio in (1, 2) and max_len <= req_table.shape[1] // ratio
    assert req_table.stride(1) == 1
    if candidate_mask is not None:
        assert candidate_mask.shape[1] >= max_len and candidate_mask.stride(1) == 1
    if candidate_blocks is not None or return_block_scores:
        assert candidate_block_size in (1, 2, 4, 8, 16, 32, 64)
    if candidate_blocks is not None:
        assert candidate_mask is None and not return_block_scores
        assert candidate_blocks.shape[0] == q.shape[0]
        assert candidate_blocks.dtype == torch.int32
        assert candidate_blocks.stride(1) == 1
        max_len = candidate_blocks.shape[1] * candidate_block_size
    batch, heads, _ = q.shape
    q = q.contiguous()
    weights = weights.to(torch.bfloat16).contiguous()
    req = req.contiguous()
    lens = lens.contiguous()
    # Rows aligned for DeepSelect top-k (128B) also suit candidate-amax (8 floats).
    out = aligned_new_empty(
        shape=(batch, max_len),
        dtype=torch.float32,
        device=q.device,
        alignment_bytes=get_input_stride_alignment_bytes(),
    )
    block_scores = (
        aligned_new_empty(
            shape=(batch, triton.cdiv(max_len, candidate_block_size)),
            dtype=torch.float32,
            device=q.device,
            alignment_bytes=16,
        )
        if return_block_scores
        else None
    )
    result = (out, block_scores) if return_block_scores else out
    if not batch or not max_len:
        return result
    if (
        not use_fp8
        and 1 < rows_per_request <= 16
        and batch % rows_per_request == 0
        and heads == 32
        and candidate_mask is None
        and candidate_blocks is None
        and not return_block_scores
        and current_arch().is_sm(9)
    ):
        groups = batch // rows_per_request
        workers = min(
            triton.cdiv(max_len, 128), triton.cdiv(current_arch().num_sms * 4, groups)
        )
        _fp4_index_logits_paged_grouped_kernel[(groups, workers)](
            q,
            weights,
            req,
            req_table,
            lens,
            table,
            out,
            max_len,
            page_size,
            table.stride(0),
            req_table.stride(0),
            out.stride(0),
            q.stride(0),
            q.stride(1),
            weights.stride(0),
            RATIO=ratio,
            GROUP=rows_per_request,
            LANES=triton.next_power_of_2(rows_per_request),
            BLOCK_L=128,
            HALF_D=INDEX_HEAD_DIM // 2,
            H=heads,
            num_warps=4,
        )
        return out
    if (
        not use_fp8
        and batch <= _PAGED_BALANCED_MAX_BATCH
        and candidate_blocks is None
        and not return_block_scores
    ):
        _launch_fp4_index_logits_paged_balanced(
            q,
            weights,
            req,
            req_table,
            lens,
            table,
            candidate_mask,
            out,
            page_size,
            max_len,
            ratio,
        )
        return out
    num_sms = current_arch().num_sms
    block_l = 128 if use_fp8 and heads == 32 else 64
    waves = 8 if use_fp8 and heads == 32 else 4
    packed_k = (
        pack_candidate_keys
        and use_fp8
        and heads == 32
        and candidate_blocks is not None
        and table.stride(1) == 1
        and table.stride(0) % 4 == 0
        and table.storage_offset() % 4 == 0
    )
    assert k_reuse_group_size in (-1, 1, 2)
    group_size = k_reuse_group_size
    if group_size == -1:
        group_size = verify_tokens_per_request
        assert group_size > 0 and batch % group_size == 0
    if (
        not use_fp8
        or heads != 32
        or batch % group_size
        or candidate_mask is not None
        or candidate_blocks is not None
    ):
        group_size = 1
    # The extra byte per score tile fits in the selection-scratch reserve.
    repair = (
        torch.empty(
            (batch, triton.cdiv(max_len, block_l)), dtype=torch.uint8, device=q.device
        )
        if use_fp8
        else None
    )

    # Use the caller's stream for both passes; no selection or publication may
    # consume the provisional FP8 scores before the BF16 repairs complete.
    def launch_paged(*, fp8, repair_only):
        programs = batch
        workers = min(
            triton.cdiv(max_len, block_l), triton.cdiv(num_sms * waves, programs)
        )
        _fp4_index_logits_paged_kernel[(programs, workers)](
            q,
            weights,
            req,
            req_table,
            lens,
            table,
            candidate_mask,
            out,
            candidate_blocks,
            block_scores,
            repair,
            max_len,
            page_size,
            table.stride(0),
            req_table.stride(0),
            candidate_mask.stride(0) if candidate_mask is not None else 0,
            out.stride(0),
            candidate_blocks.stride(0) if candidate_blocks is not None else 0,
            block_scores.stride(0) if block_scores is not None else 0,
            q.stride(0),
            q.stride(1),
            weights.stride(0),
            H=heads,
            HALF_D=INDEX_HEAD_DIM // 2,
            RATIO=ratio,
            HAS_MASK=candidate_mask is not None,
            USE_CANDIDATES=candidate_blocks is not None,
            CANDIDATE_BLOCK_SIZE=candidate_block_size,
            WRITE_BLOCK_SCORES=return_block_scores,
            BLOCK_L=block_l,
            USE_FP8=fp8,
            REPAIR_FP8=repair_only,
            COMPACT_PACKED_K=packed_k and fp8,
            num_warps=4,
        )

    if group_size > 1:
        requests = batch // group_size
        workers = min(
            triton.cdiv(max_len, block_l), triton.cdiv(num_sms * waves, requests)
        )
        _fp8_index_logits_grouped_kernel[(requests, workers)](
            q,
            weights,
            req,
            req_table,
            lens,
            table,
            out,
            block_scores,
            repair,
            max_len,
            page_size,
            table.stride(0),
            req_table.stride(0),
            out.stride(0),
            block_scores.stride(0) if block_scores is not None else 0,
            q.stride(0),
            q.stride(1),
            weights.stride(0),
            RATIO=ratio,
            BLOCK_L=block_l,
            CANDIDATE_BLOCK_SIZE=candidate_block_size,
            WRITE_BLOCK_SCORES=return_block_scores,
            GROUP_SIZE=group_size,
            GROUP_LANES=triton.next_power_of_2(group_size),
            num_warps=4,
        )
    else:
        launch_paged(fp8=use_fp8, repair_only=False)
    if use_fp8:
        launch_paged(fp8=False, repair_only=True)
    return result


@triton.jit
def _e2m1_decode_bits(code):
    # Same values as _e2m1_decode (including -0.0), built from the fp32 bit pattern.
    c = code.to(tl.int32)
    e = (c >> 1) & 3
    m = c & 1
    bits = tl.where(e == 0, m * 0x3F000000, ((e + 126) << 23) | (m << 22))
    return (bits | ((c >> 3) << 31)).to(tl.float32, bitcast=True)


@triton.jit
def _fp4_index_k_tile(
    table_ptr,
    slot,
    valid,
    page_size,
    row_stride,
    BLOCK_L: tl.constexpr,
    HALF_D: tl.constexpr,
):
    """One tile of index-K rows as the BF16 even/odd halves _fp4_index_logits_tile builds."""
    offs_i = tl.arange(0, HALF_D)
    page = slot // page_size
    off = slot % page_size
    row_base = page * row_stride
    pay_off = tl.multiple_of(row_base + off * INDEX_K_PAYLOAD_BYTES, 16)
    pay = tl.load(
        table_ptr + pay_off[:, None] + offs_i[None, :], mask=valid[:, None], other=0
    )
    sc_off = row_base + page_size * INDEX_K_PAYLOAD_BYTES + off * INDEX_K_SCALE_BYTES
    offs_s = tl.arange(0, INDEX_K_SCALE_BYTES)
    exps = tl.load(
        table_ptr + sc_off[:, None] + offs_s[None, :], mask=valid[:, None], other=127
    )
    scale = tl.exp2(exps.to(tl.float32) - 127.0)
    # Byte i holds elements 2i and 2i+1, which use e8m0 block i // 16.
    scale = tl.reshape(
        tl.broadcast_to(
            scale[:, :, None],
            (BLOCK_L, INDEX_K_SCALE_BYTES, HALF_D // INDEX_K_SCALE_BYTES),
        ),
        (BLOCK_L, HALF_D),
    )
    k_low = (_e2m1_decode_bits(pay & 0x0F) * scale).to(tl.bfloat16)
    k_high = (_e2m1_decode_bits(pay >> 4) * scale).to(tl.bfloat16)
    return k_low, k_high


@triton.jit
def _fp4_index_logits_from_k(q_even, q_odd, w, k_low, k_high, valid):
    acc = tl.dot(q_even, tl.trans(k_low))  # [H, BLOCK_L] fp32
    acc += tl.dot(q_odd, tl.trans(k_high))
    # Same rounding points as _fp4_index_logits_tile.
    s = acc.to(tl.bfloat16).to(tl.float32)
    s = tl.maximum(s, 0.0)
    s = (s * w[:, None]).to(tl.bfloat16).to(tl.float32)
    logit = tl.sum(s, axis=0).to(tl.bfloat16).to(tl.float32)
    return tl.where(valid, logit, float("-inf"))


@triton.jit
def _fp4_index_row_query(
    q_ptr,
    w_ptr,
    b,
    stride_qb,
    stride_qh,
    stride_wb,
    H: tl.constexpr,
    HALF_D: tl.constexpr,
):
    offs_h = tl.arange(0, H)
    offs_i = tl.arange(0, HALF_D)
    q = q_ptr + b * stride_qb + offs_h[:, None] * stride_qh + 2 * offs_i[None, :]
    q_even = tl.load(q)
    q_odd = tl.load(q + 1)
    w = tl.load(w_ptr + b * stride_wb + offs_h).to(tl.float32)
    return q_even, q_odd, w


@triton.jit
def _fp4_index_logits_paged_grouped_kernel(
    q,
    weights,
    req,
    req_table,
    lens,
    table,
    out,
    width,
    page_size,
    cache_stride,
    req_stride,
    out_stride,
    stride_qb,
    stride_qh,
    stride_wb,
    RATIO: tl.constexpr,
    GROUP: tl.constexpr,
    LANES: tl.constexpr,
    BLOCK_L: tl.constexpr,
    HALF_D: tl.constexpr,
    H: tl.constexpr,
):
    first = tl.program_id(0) * GROUP
    lanes = tl.arange(0, LANES)
    max_len = tl.minimum(
        tl.max(tl.load(lens + first + lanes, lanes < GROUP, 0), 0), width
    )
    request = tl.load(req + first).to(tl.int64)
    for tile in range(tl.program_id(1), tl.cdiv(max_len, BLOCK_L), tl.num_programs(1)):
        cols = tile * BLOCK_L + tl.arange(0, BLOCK_L)
        valid = cols < max_len
        slots = (
            tl.load(req_table + request * req_stride + cols * RATIO, valid, 0).to(
                tl.int64
            )
            // RATIO
        )
        k_low, k_high = _fp4_index_k_tile(
            table, slots, valid, page_size, cache_stride, BLOCK_L, HALF_D
        )
        for offset in tl.range(GROUP, loop_unroll_factor=1):
            row = first + offset
            q_even, q_odd, w = _fp4_index_row_query(
                q, weights, row, stride_qb, stride_qh, stride_wb, H, HALF_D
            )
            visible = cols < tl.minimum(tl.load(lens + row), width)
            logits = _fp4_index_logits_from_k(q_even, q_odd, w, k_low, k_high, visible)
            tl.store(out + row * out_stride + cols, logits, cols < width)


@triton.jit
def _fp4_index_logits_paged_balanced_kernel(
    q_ptr,
    w_ptr,
    req_ptr,
    req_table_ptr,
    lens_ptr,
    table_ptr,
    mask_ptr,
    out_ptr,
    B,
    L,
    page_size,
    row_stride,
    req_stride,
    mask_stride,
    out_stride,
    stride_qb,
    stride_qh,
    stride_wb,
    H: tl.constexpr,
    HALF_D: tl.constexpr,
    RATIO: tl.constexpr,
    HAS_MASK: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    # Every program takes an equal, contiguous share of all rows' tiles, so one long
    # row is spread over the whole GPU instead of a fixed number of CTAs per row.
    rows = tl.arange(0, BLOCK_B)
    tiles = tl.cdiv(
        tl.minimum(tl.load(lens_ptr + rows, mask=rows < B, other=0), L), BLOCK_L
    ).to(tl.int64)
    total = tl.sum(tiles, 0)
    pid = tl.program_id(0).to(tl.int64)
    start = pid * total // tl.num_programs(0)
    end = (pid + 1) * total // tl.num_programs(0)
    b = tl.sum((tl.cumsum(tiles, 0) <= start).to(tl.int32), 0)
    row_start = tl.sum(tl.where(rows < b, tiles, 0), 0)
    t = start
    # One pass per row in the share; the inner loop body has no row bookkeeping.
    while t < end:
        n_vis = tl.minimum(tl.load(lens_ptr + b), L)
        row_end = row_start + tl.cdiv(n_vis, BLOCK_L)
        stop = tl.minimum(row_end, end)
        req = tl.load(req_ptr + b).to(tl.int64)
        q_even, q_odd, w = _fp4_index_row_query(
            q_ptr, w_ptr, b, stride_qb, stride_qh, stride_wb, H, HALF_D
        )
        for tile in range(t, stop):
            offs_l = (tile - row_start) * BLOCK_L + tl.arange(0, BLOCK_L)
            valid = offs_l < n_vis
            if HAS_MASK:
                valid = valid & tl.load(
                    mask_ptr + b * mask_stride + offs_l,
                    mask=offs_l < n_vis,
                    other=False,
                )
            slot = (
                tl.load(
                    req_table_ptr + req * req_stride + offs_l * RATIO,
                    mask=valid,
                    other=0,
                ).to(tl.int64)
                // RATIO
            )
            k_low, k_high = _fp4_index_k_tile(
                table_ptr, slot, valid, page_size, row_stride, BLOCK_L, HALF_D
            )
            logit = _fp4_index_logits_from_k(q_even, q_odd, w, k_low, k_high, valid)
            tl.store(out_ptr + b * out_stride + offs_l, logit, mask=offs_l < L)
        t = stop
        b += 1
        row_start = row_end


def _launch_fp4_index_logits_paged_balanced(
    q,
    weights,
    req,
    req_table,
    lens,
    table,
    candidate_mask,
    out,
    page_size,
    max_len,
    ratio,
    programs_per_sm=8,
    num_warps=4,
    block_l=128,
):
    batch, heads, _ = q.shape
    num_sms = current_arch().num_sms
    _fp4_index_logits_paged_balanced_kernel[(num_sms * programs_per_sm,)](
        q,
        weights,
        req,
        req_table,
        lens,
        table,
        candidate_mask,
        out,
        batch,
        max_len,
        page_size,
        table.stride(0),
        req_table.stride(0),
        candidate_mask.stride(0) if candidate_mask is not None else 0,
        out.stride(0),
        q.stride(0),
        q.stride(1),
        weights.stride(0),
        H=heads,
        HALF_D=INDEX_HEAD_DIM // 2,
        RATIO=ratio,
        HAS_MASK=candidate_mask is not None,
        BLOCK_L=block_l,
        BLOCK_B=triton.next_power_of_2(batch),
        num_warps=num_warps,
    )
