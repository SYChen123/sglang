"""CPU contracts for SGLang's caller-owned PR176 expansion workspace."""

import sys
import unittest
from contextlib import ExitStack
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe import mega_moe_sm90_weight_reuse as reuse
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class WeightReuseContracts(unittest.TestCase):
    def setUp(self):
        self.dg = ModuleType("deep_gemm")
        self.dg.expand_mxfp4_mega_moe_weights = MagicMock()
        self.dg.build_mxfp4_mega_moe_expert_mask = MagicMock()
        self.experts = SimpleNamespace(
            _mega_moe_sm90_fused_fp4=True,
            w13_weight=torch.empty((4, 2, 4, 16384), dtype=torch.int8, device="meta"),
            w2_weight=torch.empty((4, 2, 2, 16384), dtype=torch.int8, device="meta"),
        )
        self.buf = SimpleNamespace(
            l2_act_sf_gran_k=128,
            num_max_tokens_per_rank=1024,
            num_experts=16,
            topk_idx=torch.empty((1024, 2), dtype=torch.int64, device="meta"),
            group=SimpleNamespace(size=lambda: 4, rank=lambda: 1),
        )
        self.l1 = (self.experts.w13_weight, object(), object())
        self.l2 = (self.experts.w2_weight, object(), object())

    def context(self, mode):
        stack = ExitStack()
        stack.enter_context(patch.dict(sys.modules, {"deep_gemm": self.dg}))
        stack.enter_context(
            envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_SM90_WEIGHT_REUSE.override(mode)
        )
        stack.enter_context(
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False)
        )
        return stack

    def test_sequential_layers_share_storage_but_refresh_contents(self):
        with self.context("full"):
            a = reuse.prepare_sm90_mxfp4_weight_reuse(self.experts, self.buf)
            b = reuse.prepare_sm90_mxfp4_weight_reuse(self.experts, self.buf)
            self.assertIs(a, b)
            self.assertGreater(reuse.sm90_weight_reuse_workspace_bytes(self.buf), 0)
            for l1 in (self.l1, (self.l1[0], object(), object())):
                actual = reuse.expand_sm90_mxfp4_weights_for_call(
                    self.experts, self.buf, l1, self.l2, 512
                )
                self.assertIs(actual, a.weights)
                self.assertIs(
                    self.dg.expand_mxfp4_mega_moe_weights.call_args.args[0], l1
                )
            self.assertEqual(self.dg.expand_mxfp4_mega_moe_weights.call_count, 2)

    def test_mask_union_precedes_expansion_and_uses_physical_rank_offset(self):
        order = []
        self.dg.build_mxfp4_mega_moe_expert_mask.side_effect = lambda *_: order.append(
            "mask"
        )
        self.dg.expand_mxfp4_mega_moe_weights.side_effect = lambda *_, **__: (
            order.append("expand")
        )
        with (
            self.context("mask"),
            patch.object(
                reuse.dist,
                "all_reduce",
                side_effect=lambda *_, **__: order.append("union"),
            ) as union,
        ):
            actual = reuse.expand_sm90_mxfp4_weights_for_call(
                self.experts, self.buf, self.l1, self.l2, 512
            )
            workspace = self.buf._sm90_mxfp4_weight_reuse
            self.assertIs(actual, workspace.weights)
            self.assertEqual(order, ["mask", "union", "expand"])
            self.assertEqual(workspace.route_ids.dtype, torch.int32)
            self.assertEqual(workspace.mask.shape, (16,))
            self.assertIs(union.call_args.kwargs["group"], self.buf.group)
            args = self.dg.expand_mxfp4_mega_moe_weights.call_args.kwargs
            self.assertIs(args["active_mask"], workspace.mask)
            self.assertEqual(args["expert_offset"], 4)

    def test_decode_uses_packed_and_bound_is_independent_of_local_rows(self):
        with self.context("mask"), patch.object(reuse.dist, "all_reduce") as union:
            self.assertIsNone(
                reuse.expand_sm90_mxfp4_weights_for_call(
                    self.experts, self.buf, self.l1, self.l2, 32
                )
            )
            union.assert_not_called()
            # Capacity is the shared fallback when no per-call bound is known.
            self.assertIsNotNone(
                reuse.expand_sm90_mxfp4_weights_for_call(
                    self.experts, self.buf, self.l1, self.l2, None
                )
            )
            union.assert_called_once()

    def test_missing_preallocation_is_rejected_inside_capture(self):
        with (
            self.context("full"),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=True),
        ):
            with self.assertRaisesRegex(RuntimeError, "before CUDA Graph"):
                reuse.prepare_sm90_mxfp4_weight_reuse(self.experts, self.buf)

    def test_workspace_contract_and_opt_out(self):
        with self.context("none"):
            self.assertIsNone(
                reuse.prepare_sm90_mxfp4_weight_reuse(self.experts, self.buf)
            )
        with self.context("invalid"), self.assertRaises(ValueError):
            reuse.prepare_sm90_mxfp4_weight_reuse(self.experts, self.buf)
        self.buf.l2_act_sf_gran_k = 64
        with self.context("full"), self.assertRaisesRegex(ValueError, "gran_k=128"):
            reuse.prepare_sm90_mxfp4_weight_reuse(self.experts, self.buf)


if __name__ == "__main__":
    unittest.main()
