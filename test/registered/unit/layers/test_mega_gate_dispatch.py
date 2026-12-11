"""Routing eligibility for target verification and DSPARK draft rows."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe import mega_gate
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestMegaGateDispatch(unittest.TestCase):
    def test_draft_and_target_share_buffer_and_feature_guards(self):
        rows = torch.empty(96, 5120, dtype=torch.bfloat16)
        moe = SimpleNamespace(mega_gate_supported=True)
        backend = SimpleNamespace(is_megamoe=lambda: True)
        context = SimpleNamespace(sp_active=False)
        with (
            envs.SGLANG_OPT_DEEPGEMM_MEGA_GATE.override(True),
            envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(128),
            patch.object(mega_gate, "get_moe_a2a_backend", return_value=backend),
            patch.object(mega_gate, "get_forward", return_value=context),
        ):
            for mode in (
                ForwardMode.EXTEND,
                ForwardMode.DECODE,
                ForwardMode.TARGET_VERIFY,
                ForwardMode.DRAFT_EXTEND_V2,
            ):
                batch = SimpleNamespace(forward_mode=mode)
                with self.subTest(mode=mode):
                    self.assertTrue(mega_gate.should_use_mega_gate(moe, rows, batch))
                    with envs.SGLANG_OPT_DEEPGEMM_MEGA_GATE.override(False):
                        self.assertFalse(
                            mega_gate.should_use_mega_gate(moe, rows, batch)
                        )
                    context.sp_active = True
                    self.assertFalse(mega_gate.should_use_mega_gate(moe, rows, batch))
                    context.sp_active = False
                    with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(
                        64
                    ):
                        self.assertFalse(
                            mega_gate.should_use_mega_gate(moe, rows, batch)
                        )
            backend.is_megamoe = lambda: False
            self.assertFalse(mega_gate.should_use_mega_gate(moe, rows, batch))


if __name__ == "__main__":
    unittest.main()
