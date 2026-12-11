"""SM90 dispatch, CP/tail state ownership, and CUDA graph replay of shifted mHC.

Run on H200 with the SM90 DeepGEMM build on PYTHONPATH:
  python -m unittest discover -s test/registered/unit/layers -p test_dsv41_sm90_mega_mhc.py -v
"""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import deepseek_v4_mhc as mhc
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestSM90MegaMHC(unittest.TestCase):
    def setUp(self):
        self.cfg = mhc.HcConfig(4, 20, 1e-6, 1e-6, 5120, True, True)
        self.platform = SimpleNamespace(
            is_sm90=True, is_sm100=False, is_blackwell=False
        )
        for name in ("PREFILL", "DECODE"):
            ctx = getattr(envs, "SGLANG_OPT_DSV41_MEGA_MHC_SM90_" + name).override(
                False
            )
            ctx.__enter__()
            self.addCleanup(ctx.__exit__, None, None, None)
        ctx = patch.object(mhc, "get_platform", return_value=self.platform)
        ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)
        ctx = patch(
            "sglang.srt.batch_invariant_ops.is_batch_invariant_mode_enabled",
            return_value=False,
        )
        self.invariant = ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)

    def test_speculative_modes_are_decode_even_when_rows_look_like_prefill(self):
        for mode in (
            ForwardMode.DECODE,
            ForwardMode.TARGET_VERIFY,
            ForwardMode.DRAFT_EXTEND_V2,
        ):
            self.assertIs(
                mhc.mega_mhc_is_decode(SimpleNamespace(forward_mode=mode)), True
            )
        self.assertIs(
            mhc.mega_mhc_is_decode(SimpleNamespace(forward_mode=ForwardMode.EXTEND)),
            False,
        )
        self.assertIsNone(
            mhc.mega_mhc_is_decode(SimpleNamespace(forward_mode=ForwardMode.IDLE))
        )

    def test_cp_is_local_and_phase_switches_are_independent(self):
        fn = SimpleNamespace(supported_architectures=(9, 10))
        with patch.dict(sys.modules, {"deep_gemm": SimpleNamespace(mega_mhc=fn)}):
            self.assertFalse(mhc._can_use_mega_mhc(self.cfg, False))
            self.assertFalse(mhc._can_use_mega_mhc(self.cfg, True))
            with envs.SGLANG_OPT_DSV41_MEGA_MHC_SM90_PREFILL.override(True):
                self.assertTrue(mhc._can_use_mega_mhc(self.cfg, False))
                self.assertFalse(mhc._can_use_mega_mhc(self.cfg, True))
            with envs.SGLANG_OPT_DSV41_MEGA_MHC_SM90_DECODE.override(True):
                self.assertTrue(mhc._can_use_mega_mhc(self.cfg, True))
                self.invariant.return_value = True
                self.assertFalse(mhc._can_use_mega_mhc(self.cfg, True))

    def test_requested_unsupported_build_fails_clearly(self):
        with (
            envs.SGLANG_OPT_DSV41_MEGA_MHC_SM90_PREFILL.override(True),
            patch.dict(sys.modules, {"deep_gemm": SimpleNamespace()}),
            self.assertRaisesRegex(RuntimeError, "does not advertise SM90"),
        ):
            mhc._can_use_mega_mhc(self.cfg, False)

    def test_tail_selection_and_engram_invalidate_the_right_state(self):
        r = torch.arange(6 * 4 * 8).reshape(6, 4, 8)
        pre = torch.randn(6, 4)
        normed = torch.randn(6, 8)
        stats = (torch.randn(6, 4), torch.randn(6, 4), torch.randn(6, 4, 4))
        state = mhc.HcState(r, pre, mhc.HcNormed(normed), stats)
        ids = torch.tensor([1, 3, 5])
        tail = state.take_rows(lambda t: t.index_select(0, ids))
        for actual, expected in zip(
            (tail.residual, tail.pre, tail.input.rows, *tail.stats),
            (r, pre, normed, *stats),
        ):
            torch.testing.assert_close(actual, expected[ids])
        rewritten = tail.with_residual(tail.residual + 1)
        self.assertIsNone(rewritten.input)
        self.assertIsNone(rewritten.stats)
        self.assertIs(rewritten.pre, tail.pre)

    def test_independent_tail_graph_closes_only_its_encoder_seam(self):
        from sglang.srt.models import deepseek_v4 as model_module

        for replay in (False, True):
            with self.subTest(replay=replay):
                ids = torch.arange(4)
                selected = torch.tensor([1, 3])
                tail = SimpleNamespace(
                    scatter_indices=None,
                    positions=ids[selected],
                    rows=lambda t: t.index_select(0, selected),
                )
                backend = SimpleNamespace(
                    tail_forward_metadata=SimpleNamespace(late_layer_tail=tail),
                    enter_late_layer_tail=Mock(return_value=object()),
                    exit_late_layer_tail=Mock(),
                )
                closed = []

                def layer_forward(layer, **kwargs):
                    state = kwargs["hidden_states"]
                    close = not kwargs["allow_cross_layer_fusion"]
                    closed.append(close)
                    residual = state.residual + 1
                    pre = torch.ones(residual.shape[:2])
                    return mhc.HcState(
                        residual,
                        pre,
                        None if close else mhc.HcNormed(residual.sum(1)),
                        None if close else (pre, pre, pre[:, :, None]),
                    )

                class Layer:
                    engram = None
                    hc_cfg = self.cfg
                    __call__ = layer_forward

                model = SimpleNamespace(
                    pp_group=SimpleNamespace(world_size=1),
                    engram_hasher=None,
                    late_layer_start=2,
                    start_layer=0,
                    end_layer=3,
                    _check_late_layer_tail_readers=Mock(),
                    decoder_replay_tail=None,
                    tail_writes_source_kv=False,
                    layers=[Layer() for _ in range(3)],
                )
                handoff = Mock(
                    side_effect=lambda tensors, batch: (tensors[0], tensors[1], [])
                )
                batch = SimpleNamespace(
                    forward_mode=ForwardMode.EXTEND,
                    is_extend_in_batch=True,
                    tail_bucket_rows_per_rank=2 if replay else None,
                )
                read = SimpleNamespace(next_boundary=None)
                read.bind = lambda *args: read
                residuals = SimpleNamespace(
                    start=lambda batch: None,
                    clear=lambda batch: None,
                    set_written=lambda state, batch: state,
                    read_output=lambda state, *args: state,
                )
                with (
                    patch.object(model_module, "_is_cuda", True),
                    patch.object(model_module, "_is_hip", False),
                    patch.object(model_module, "residual_batch", residuals),
                    patch.object(model_module.hc_boundary, "HcRead", return_value=read),
                    patch.object(
                        model_module.hc_boundary,
                        "materialize",
                        side_effect=lambda state, *args, **kw: state,
                    ),
                    patch.object(
                        model_module,
                        "get_parallel",
                        return_value=SimpleNamespace(attn_dp_size=1),
                    ),
                    patch.object(
                        model_module,
                        "get_forward",
                        return_value=SimpleNamespace(
                            sp_active=False,
                            prefill_tail_replay=handoff if replay else None,
                        ),
                    ),
                    patch.object(
                        model_module, "get_attn_backend", return_value=backend
                    ),
                    patch.object(model_module, "is_cp_active", return_value=False),
                    patch.object(
                        model_module, "is_in_breakable_cuda_graph", return_value=False
                    ),
                    patch.object(
                        model_module, "check_cuda_graph_backend", return_value=True
                    ),
                    patch.object(
                        model_module,
                        "get_moe_a2a_backend",
                        return_value=SimpleNamespace(is_none=lambda: True),
                    ),
                ):
                    result = (
                        model_module.DeepseekV4Model._forward_layers_hc_pre_from_prev(
                            model, ids, torch.zeros(4, 4, 8), batch, ids, ids, False, []
                        )
                    )
                self.assertEqual(
                    closed, [False, True] if replay else [False, False, False]
                )
                self.assertEqual(handoff.call_count, int(replay))
                if replay:
                    tensors = handoff.call_args.args[0]
                    self.assertEqual(len(tensors), 5)
                    torch.testing.assert_close(tensors[0], torch.full((2, 4, 8), 2.0))
                    torch.testing.assert_close(tensors[1], torch.ones(2, 4))
                self.assertIs(result[2], tail)
                backend.exit_late_layer_tail.assert_called_once()

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9,
        "requires SM90",
    )
    def test_real_boundary_graph_replays_and_tail_stats(self):
        torch.manual_seed(123)
        norm = SimpleNamespace(
            weight=torch.ones(5120, device="cuda", dtype=torch.bfloat16),
            variance_epsilon=1e-6,
        )
        hc = mhc.HcSubLayer(
            self.cfg,
            torch.randn(24, 20480, device="cuda") * 0.01,
            torch.ones(3, device="cuda"),
            torch.zeros(24, device="cuda"),
            norm,
        )
        boundary = mhc.HcNextBoundary(norm, False, True, hc)
        with (
            envs.SGLANG_OPT_DSV41_MEGA_MHC_SM90_PREFILL.override(True),
            envs.SGLANG_OPT_DSV41_MEGA_MHC_SM90_DECODE.override(True),
        ):
            for mode, rows in (
                (ForwardMode.EXTEND, 32),
                (ForwardMode.EXTEND, 4096),
                (ForwardMode.TARGET_VERIFY, 16),
                (ForwardMode.DRAFT_EXTEND_V2, 5),
                (ForwardMode.DRAFT_EXTEND_V2, 16),
                (ForwardMode.DRAFT_EXTEND_V2, 80),
            ):
                is_decode = mhc.mega_mhc_is_decode(SimpleNamespace(forward_mode=mode))
                y = torch.randn(rows, 5120, device="cuda", dtype=torch.bfloat16)
                r = torch.randn(rows, 4, 5120, device="cuda", dtype=torch.bfloat16)
                coeff = (
                    torch.rand(rows, 4, device="cuda"),
                    torch.rand(rows, 4, device="cuda"),
                    torch.rand(rows, 4, 4, device="cuda").softmax(-1),
                )

                def run():
                    return mhc._post_fusion(hc, y, r, coeff, boundary, is_decode)

                run()
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    state = run()
                for replay in range(3):
                    y.fill_(0.1 * (replay + 1))
                    graph.replay()
                    updated = y.float()[:, None, :] * coeff[1][:, :, None]
                    for j in range(4):
                        updated = (
                            updated + r[:, j : j + 1].float() * coeff[2][:, j, :, None]
                        )
                    updated = updated.bfloat16()
                    collapsed = (
                        (updated.float() * coeff[0][:, :, None])
                        .sum(1)
                        .bfloat16()
                        .float()
                    )
                    normalized = (
                        collapsed
                        * torch.rsqrt(collapsed.square().mean(-1, keepdim=True) + 1e-6)
                    ).bfloat16()
                    for actual, expected in (
                        (state.residual, updated),
                        (state.input.rows, normalized),
                    ):
                        diff = (
                            actual.float() - expected.float()
                        ).square().sum() / expected.float().square().sum()
                        self.assertLess(diff.item(), 5e-5)
                        self.assertTrue(torch.isfinite(actual).all())
                    expected_stats = mhc.mix_stats(hc, state.residual)
                    for actual, expected in zip(state.stats, expected_stats):
                        torch.testing.assert_close(
                            actual, expected, rtol=2e-3, atol=2e-3
                        )
                ids = torch.arange(min(rows, 17), device="cuda")
                tail = state.take_rows(lambda t: t.index_select(0, ids))
                self.assertEqual(tail.input.rows.shape[0], len(ids))
                for actual, expected in zip(tail.stats, state.stats):
                    torch.testing.assert_close(actual, expected[ids])


if __name__ == "__main__":
    unittest.main()
