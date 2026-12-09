"""Caller-owned FP8 tiles for the optional DeepGEMM PR176 SM90 path.

The tiles share the communication buffer's lifetime and serialization contract.
Their storage is reused across sequential layers; their contents are refreshed
for every layer invocation on the same stream as the consuming MegaMoE kernel.
"""

from typing import NamedTuple, Optional

import torch
import torch.distributed as dist

from sglang.srt.environ import envs


class _WeightReuse(NamedTuple):
    mode: str
    weights: tuple[torch.Tensor, torch.Tensor]
    route_ids: Optional[torch.Tensor]
    mask: Optional[torch.Tensor]


def prepare_sm90_mxfp4_weight_reuse(experts, buf):
    mode = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_SM90_WEIGHT_REUSE.get()
    if mode not in ("none", "full", "mask"):
        raise ValueError("SM90 MegaMoE weight reuse must be none, full, or mask")
    if mode == "none" or not getattr(experts, "_mega_moe_sm90_fused_fp4", False):
        return None

    import deep_gemm

    required = ["expand_mxfp4_mega_moe_weights"]
    if mode == "mask":
        required.append("build_mxfp4_mega_moe_expert_mask")
    if not all(callable(getattr(deep_gemm, name, None)) for name in required):
        raise RuntimeError("SM90 weight reuse requires the final DeepGEMM PR #176 APIs")
    if buf.l2_act_sf_gran_k != 128:
        raise ValueError("SM90 weight reuse requires l2_act_sf_gran_k=128")
    packed = (experts.w13_weight, experts.w2_weight)
    if any(w.ndim != 4 or w.shape[-1] != 16384 for w in packed):
        raise ValueError("SM90 weight reuse requires tiled MXFP4 expert parameters")

    workspace = getattr(buf, "_sm90_mxfp4_weight_reuse", None)
    if workspace is not None:
        if workspace.mode != mode or any(
            expanded.shape != (*weight.shape[:3], 32768)
            or expanded.device != weight.device
            for expanded, weight in zip(workspace.weights, packed)
        ):
            raise RuntimeError("SM90 weight reuse workspace does not match this layer")
        return workspace
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "Allocate SM90 weight reuse buffers before CUDA Graph capture / KV sizing"
        )

    weights = tuple(
        torch.empty((*w.shape[:3], 32768), dtype=torch.float8_e4m3fn, device=w.device)
        for w in packed
    )
    route_ids = (
        torch.empty_like(buf.topk_idx, dtype=torch.int32) if mode == "mask" else None
    )
    mask = (
        torch.empty(buf.num_experts, dtype=torch.int32, device=packed[0].device)
        if mode == "mask"
        else None
    )
    workspace = _WeightReuse(mode, weights, route_ids, mask)
    buf._sm90_mxfp4_weight_reuse = workspace
    return workspace


def sm90_weight_reuse_workspace_bytes(buf):
    workspace = getattr(buf, "_sm90_mxfp4_weight_reuse", None)
    if workspace is None:
        return 0
    return sum(
        t.nbytes
        for t in (*workspace.weights, workspace.route_ids, workspace.mask)
        if t is not None
    )


def expand_sm90_mxfp4_weights_for_call(experts, buf, l1, l2, num_tokens_bound):
    # All EP ranks must make the same collective / tile decision, including idle
    # ranks. Use the shared bound or buffer capacity, never local y.size(0).
    if envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_SM90_WEIGHT_REUSE.get() == "none":
        return None
    bound = (
        buf.num_max_tokens_per_rank if num_tokens_bound is None else num_tokens_bound
    )
    if bound <= 256:
        return None
    workspace = prepare_sm90_mxfp4_weight_reuse(experts, buf)
    if workspace is None:
        return None

    import deep_gemm

    if workspace.mode == "mask":
        # Routes are already physical IDs after EPLB; unused capacity is -1.
        # PR176's mask builder takes int32 IDs. Copy into stable graph storage.
        workspace.route_ids.copy_(buf.topk_idx)
        deep_gemm.build_mxfp4_mega_moe_expert_mask(workspace.route_ids, workspace.mask)
        if buf.group.size() > 1:
            dist.all_reduce(workspace.mask, op=dist.ReduceOp.MAX, group=buf.group)
        deep_gemm.expand_mxfp4_mega_moe_weights(
            l1,
            l2,
            workspace.weights,
            active_mask=workspace.mask,
            expert_offset=buf.group.rank() * l1[0].shape[0],
        )
    else:
        deep_gemm.expand_mxfp4_mega_moe_weights(l1, l2, workspace.weights)
    return workspace.weights
