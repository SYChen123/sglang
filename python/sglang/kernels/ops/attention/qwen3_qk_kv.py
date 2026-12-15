"""Optional MegaKernels path for Qwen3-8B dense BF16 TP1 on SM90."""
from functools import lru_cache
import tempfile
import torch
from sglang.srt.utils.custom_op import register_custom_op


@lru_cache(maxsize=1)
def operator():
    from models.qwen3_8b.qk_norm_rope_kv.kernel import Operator

    return Operator(tempfile.mkdtemp(prefix="sglang-qwen3-qk-"))


def resolve(phase, rows):
    if phase not in ("decode", "prefill"):
        return None
    return operator().resolve(phase, rows)


def _call(phase, packed, qw, kw, table, positions, slots, keys, values):
    if resolve(phase, packed.shape[0]) is None:
        raise ValueError("Qwen3 batch exceeds the verified operand range")
    # The runner owns the physical cache IDs. Zero is the padding slot.
    return operator()(
        phase, packed, qw, kw, table, positions, slots, keys, values, checked_slots=True
    )


@register_custom_op(mutates_args=["packed", "keys", "values"])
def qwen3_qk_kv_decode(
    packed: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    table: torch.Tensor,
    positions: torch.Tensor,
    slots: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
) -> None:
    _call("decode", packed, qw, kw, table, positions, slots, keys, values)


def _empty_q(packed, *args):
    return packed.new_empty((packed.shape[0], 4096))


@register_custom_op(mutates_args=["packed", "keys", "values"], fake_impl=_empty_q)
def qwen3_qk_kv_prefill(
    packed: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    table: torch.Tensor,
    positions: torch.Tensor,
    slots: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
) -> torch.Tensor:
    return _call("prefill", packed, qw, kw, table, positions, slots, keys, values)
