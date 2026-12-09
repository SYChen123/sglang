"""Unit tests for the DeepGEMM MegaMoE interface."""

import sys
import unittest
from contextlib import ExitStack, contextmanager, nullcontext
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, call, patch

import torch

from sglang.srt.configs.shared_experts import SharedExpertsConfig
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_location_dispatch import ExpertLocationDispatchInfo
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.moe import MoeA2ABackend, MoeRunnerBackend
from sglang.srt.layers.moe import mega_gate as mega_gate_runtime
from sglang.srt.layers.moe import mega_moe, mega_moe_sm90
from sglang.srt.layers.moe import topk as topk_module
from sglang.srt.layers.moe.fused_moe_triton import layer as fused_moe_layer_module
from sglang.srt.layers.moe.topk import TopK
from sglang.srt.layers.moe.utils import draft_model_build_scope
from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import (
    get_context,
    get_exec,
    get_flags,
    get_model,
    get_parallel,
)

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


class TestDeepGemmMegaMoeApi(CustomTestCase):
    def setUp(self):
        super().setUp()
        mega_moe._MEGA_MOE_SYMM_BUFFER.clear()
        self.deep_gemm = ModuleType("deep_gemm")
        self.deep_gemm.num_sms = 132
        self.deep_gemm.get_num_sms = MagicMock(
            side_effect=lambda: self.deep_gemm.num_sms
        )
        self.deep_gemm.set_num_sms = MagicMock(
            side_effect=lambda num_sms: setattr(self.deep_gemm, "num_sms", num_sms)
        )
        self.deep_gemm.destroy_localizer = MagicMock()
        max_num_sms = patch.object(mega_moe, "_mega_moe_max_num_sms", return_value=130)
        self.max_num_sms = max_num_sms.start()
        self.addCleanup(max_num_sms.stop)

    def tearDown(self):
        mega_moe._MEGA_MOE_SYMM_BUFFER.clear()
        super().tearDown()

    def test_mxf4_buffer_uses_typed_api(self):
        deep_gemm = self.deep_gemm
        expected_buffer = object()
        deep_gemm.get_symm_buffer_for_mega_moe = MagicMock(return_value=expected_buffer)
        group = object()

        with patch.dict(sys.modules, {"deep_gemm": deep_gemm}):
            actual_buffer = mega_moe._get_mega_moe_symm_buffer(
                group,
                num_experts=8,
                num_max_tokens_per_rank=64,
                num_topk=2,
                hidden=128,
                intermediate_hidden=256,
                mma_type="mxf4xmxf4",
            )

        self.assertIs(actual_buffer, expected_buffer)
        call = deep_gemm.get_symm_buffer_for_mega_moe.call_args
        self.assertEqual(call.kwargs.get("mma_type"), "mxf4xmxf4")
        self.assertNotIn("use_fp8_dispatch", call.kwargs)

    def test_buffer_cache_separates_mma_types(self):
        deep_gemm = self.deep_gemm
        expected_buffers = (object(), object())
        deep_gemm.get_symm_buffer_for_mega_moe = MagicMock(side_effect=expected_buffers)
        group = object()

        with patch.dict(sys.modules, {"deep_gemm": deep_gemm}):
            actual_buffers = tuple(
                mega_moe._get_mega_moe_symm_buffer(
                    group,
                    num_experts=8,
                    num_max_tokens_per_rank=64,
                    num_topk=2,
                    hidden=128,
                    intermediate_hidden=256,
                    mma_type=mma_type,
                )
                for mma_type in ("fp8xfp4", "mxf4xmxf4")
            )

        self.assertEqual(actual_buffers, expected_buffers)
        self.assertEqual(deep_gemm.get_symm_buffer_for_mega_moe.call_count, 2)
        self.assertEqual(
            [
                call.kwargs["mma_type"]
                for call in deep_gemm.get_symm_buffer_for_mega_moe.call_args_list
            ],
            ["fp8xfp4", "mxf4xmxf4"],
        )

    def test_buffer_cache_uses_effective_sm_budget(self):
        deep_gemm = self.deep_gemm
        deep_gemm.get_symm_buffer_for_mega_moe = MagicMock(
            side_effect=lambda *_args, **_kwargs: SimpleNamespace(
                num_sms=deep_gemm.get_num_sms()
            )
        )
        group = object()
        buffers = []

        for current_num_sms, expected_num_sms in (
            (132, 130),
            (131, 130),
            (96, 96),
            (97, 96),
            (132, 130),
        ):
            with self.subTest(current_num_sms=current_num_sms):
                deep_gemm.set_num_sms(current_num_sms)
                buf = self._get_test_buffer(group)
                buffers.append(buf)
                self.assertEqual(buf.num_sms, expected_num_sms)
                self.assertEqual(deep_gemm.get_num_sms(), current_num_sms)
                with mega_moe._configure_mega_moe_deep_gemm_num_sms(deep_gemm):
                    self.assertEqual(buf.num_sms, deep_gemm.get_num_sms())
                self.assertEqual(deep_gemm.get_num_sms(), current_num_sms)

        self.assertIs(buffers[0], buffers[1])
        self.assertIs(buffers[0], buffers[4])
        self.assertIs(buffers[2], buffers[3])
        self.assertIsNot(buffers[0], buffers[2])
        self.assertEqual(deep_gemm.get_symm_buffer_for_mega_moe.call_count, 2)

    def test_buffer_cache_separates_activation_contracts(self):
        self.deep_gemm.get_symm_buffer_for_mega_moe = MagicMock(
            side_effect=lambda *args, **kw: object()
        )
        group = object()
        with patch.dict(sys.modules, {"deep_gemm": self.deep_gemm}):
            buffers = [
                mega_moe._get_mega_moe_symm_buffer(
                    group,
                    num_experts=8,
                    num_max_tokens_per_rank=64,
                    num_topk=2,
                    hidden=128,
                    intermediate_hidden=256,
                    mma_type="nvfp4xnvfp4",
                    activation=activation,
                )
                for activation in ("swiglu", "swigluoai", "swiglu")
            ]
        self.assertIs(buffers[0], buffers[2])
        self.assertIsNot(buffers[0], buffers[1])

    def test_preallocated_buffer_preserves_sm90_fp4_workspace(self):
        group = SimpleNamespace(device_group=object())
        for fused in (False, True):
            moe = SimpleNamespace(
                experts=SimpleNamespace(num_experts=8, _mega_moe_sm90_fused_fp4=fused),
                config=SimpleNamespace(
                    num_experts_per_tok=2, hidden_size=512, moe_intermediate_size=256
                ),
                num_fused_shared_experts=0,
                mega_shared_l1_weights=None,
                n_shared_experts=0,
            )
            with (
                self.subTest(fused=fused),
                get_parallel().override(moe_ep_group=group),
                patch.object(mega_moe, "_mega_moe_mma_type", return_value="fp8xfp4"),
                patch.object(mega_moe, "_get_mega_moe_symm_buffer") as allocate,
            ):
                self.assertIs(mega_moe._mega_moe_buffer(moe), allocate.return_value)
                self.assertEqual(allocate.call_args.kwargs["sm90_fused_fp4"], fused)

    def test_buffer_allocation_without_sm_override(self):
        deep_gemm = self.deep_gemm
        self.max_num_sms.return_value = None
        deep_gemm.get_symm_buffer_for_mega_moe = MagicMock(
            side_effect=lambda *_args, **_kwargs: deep_gemm.get_num_sms()
        )

        buf = self._get_test_buffer(object())
        self.assertEqual(buf, 132)
        deep_gemm.set_num_sms.assert_not_called()

    def test_new_buffer_stops_mlopart_helper_on_sm100_only(self):
        """SM100 must stop the MLOPart helper, which blocks cuda-checkpoint, once per
        new buffer. SM90 must not call it, since that would start the helper."""
        self.deep_gemm.get_symm_buffer_for_mega_moe = MagicMock(
            side_effect=lambda *_args, **_kwargs: object()
        )
        for sm100, expected_calls in ((False, 0), (True, 1)):
            with (
                self.subTest(sm100=sm100),
                patch.object(mega_moe, "is_sm100_supported", return_value=sm100),
            ):
                mega_moe._MEGA_MOE_SYMM_BUFFER.clear()
                self.deep_gemm.destroy_localizer.reset_mock()
                group = object()
                self._get_test_buffer(group)
                self._get_test_buffer(group)
                self.assertEqual(
                    self.deep_gemm.destroy_localizer.call_count, expected_calls
                )

    def test_buffer_allocation_failure_restores_sm_budget(self):
        deep_gemm = self.deep_gemm
        deep_gemm.get_symm_buffer_for_mega_moe = MagicMock(
            side_effect=RuntimeError("allocation failed")
        )

        with self.assertRaisesRegex(RuntimeError, "allocation failed"):
            self._get_test_buffer(object())

        self.assertEqual(deep_gemm.get_num_sms(), 132)
        self.assertEqual(deep_gemm.set_num_sms.call_args_list, [call(130), call(132)])
        self.assertEqual(mega_moe._MEGA_MOE_SYMM_BUFFER, {})

    def test_mxf4_weight_transform_uses_matching_mma_type(self):
        from sglang.srt.layers.quantization import mxfp4

        deep_gemm = ModuleType("deep_gemm")
        deep_gemm.transform_sf_into_required_layout = MagicMock(
            side_effect=lambda _sf, mn, k, recipe, num_groups, disable_ue8m0_cast: (
                torch.zeros((num_groups, mn, max(1, k // 32)), dtype=torch.int32)
            )
        )
        deep_gemm.transform_weights_for_mega_moe = MagicMock(
            side_effect=lambda l1, l2, **_kwargs: (l1, l2)
        )
        method = object.__new__(mxfp4.Mxfp4MoEMethod)
        method.use_marlin = False
        method.use_deep_gemm = False
        method.use_mega_moe = True
        layer = SimpleNamespace(
            w13_weight=torch.nn.Parameter(
                torch.zeros((1, 32, 16), dtype=torch.uint8), requires_grad=False
            ),
            w13_weight_scale=torch.nn.Parameter(
                torch.zeros((1, 32, 1), dtype=torch.uint8), requires_grad=False
            ),
            w2_weight=torch.nn.Parameter(
                torch.zeros((1, 32, 16), dtype=torch.uint8), requires_grad=False
            ),
            w2_weight_scale=torch.nn.Parameter(
                torch.zeros((1, 32, 1), dtype=torch.uint8), requires_grad=False
            ),
        )

        with (
            patch.dict(sys.modules, {"deep_gemm": deep_gemm}),
            patch.object(
                mxfp4, "get_platform", return_value=SimpleNamespace(is_sm90=False)
            ),
            patch.object(mega_moe, "_mega_moe_mma_type", return_value="mxf4xmxf4"),
            # Toy shapes.
            patch.object(mega_moe, "check_mega_moe_shapes"),
        ):
            method.process_weights_after_loading(layer)

        call = deep_gemm.transform_weights_for_mega_moe.call_args
        self.assertEqual(call.kwargs.get("mma_type"), "mxf4xmxf4")

    def test_sm90_fp4_loading_keeps_packed_storage_and_replaces_layout(self):
        """Do not retain a second expert layout or expand the experts to FP8."""
        for raw_scales in (False, True):
            with self.subTest(raw_ue8m0=raw_scales):
                names = (
                    ("w13_weight_scale", "w2_weight_scale")
                    if raw_scales
                    else ("w13_weight_scale_inv", "w2_weight_scale_inv")
                )
                experts = SimpleNamespace(
                    w13_weight=torch.nn.Parameter(
                        torch.zeros((1, 256, 64), dtype=torch.int8), requires_grad=False
                    ),
                    w2_weight=torch.nn.Parameter(
                        torch.zeros((1, 128, 64), dtype=torch.int8), requires_grad=False
                    ),
                )
                for name, n in zip(names, (256, 128)):
                    setattr(
                        experts,
                        name,
                        torch.nn.Parameter(
                            torch.full(
                                (1, n, 4),
                                127 if raw_scales else 1.0,
                                dtype=torch.uint8 if raw_scales else torch.float32,
                            ),
                            requires_grad=False,
                        ),
                    )
                transformed = (
                    (
                        torch.ones_like(experts.w13_weight),
                        torch.zeros((1, 256, 1), dtype=torch.int32),
                    ),
                    (
                        torch.ones_like(experts.w2_weight),
                        torch.zeros((1, 128, 1), dtype=torch.int32),
                    ),
                )
                dg = self.deep_gemm
                dg.fp8_fp4_mega_moe = MagicMock()
                dg.mega_moe_pre_dispatch_sm90 = MagicMock()
                dg.transform_weights_for_mega_moe_sm90_fp4 = MagicMock(
                    return_value=transformed
                )
                with patch.dict(sys.modules, {"deep_gemm": dg}):
                    mega_moe_sm90.build_sm90_fp4_mega_moe_experts_weights(
                        experts, scale_names=names
                    )
                    # Re-entering weight preparation must not interleave twice.
                    mega_moe_sm90.build_sm90_fp4_mega_moe_experts_weights(
                        experts, scale_names=names
                    )
                dg.transform_weights_for_mega_moe_sm90_fp4.assert_called_once()
                self.assertEqual(
                    dg.transform_weights_for_mega_moe_sm90_fp4.call_args.kwargs, {}
                )
                for param, scale_name, pair in zip(
                    (experts.w13_weight, experts.w2_weight), names, transformed
                ):
                    self.assertEqual(param.dtype, torch.int8)
                    self.assertEqual(param.data_ptr(), pair[0].data_ptr())
                    self.assertEqual(
                        getattr(experts, scale_name).data_ptr(), pair[1].data_ptr()
                    )
                    self.assertTrue(getattr(experts, scale_name).format_ue8m0)
                self.assertTrue(experts._mega_moe_sm90_fp4_weights)
                self.assertTrue(experts._mega_moe_weights_built)
                # Raw checkpoint exponents become exact powers of two for the
                # upstream transform, not the SM100 MN-major scale layout.
                for pair in dg.transform_weights_for_mega_moe_sm90_fp4.call_args.args:
                    self.assertEqual(pair[1].dtype, torch.float32)
                    self.assertTrue(torch.equal(pair[1], torch.ones_like(pair[1])))

    def test_sm90_fused_fp4_uses_one_packed_layout_and_its_own_workspace(self):
        dg = self.deep_gemm
        dg.mega_moe_pre_dispatch_sm90 = MagicMock()
        dg.fp8_mxfp4_mega_moe = MagicMock()
        dg.transform_weights_for_mega_moe_sm90_fp4 = MagicMock()
        dg.get_symm_buffer_for_mega_moe = MagicMock(return_value=object())
        buf = SimpleNamespace(x=None, x_sf=None, topk_idx=None, topk_weights=None)
        dg.get_symm_buffer_for_sm90_mega_moe = MagicMock(return_value=buf)

        experts = torch.nn.Module()
        experts.num_experts = 8
        experts._mega_moe_nvfp4 = False
        experts._mega_moe_w4a4 = False
        scale_names = ("w13_weight_scale_inv", "w2_weight_scale_inv")
        transformed = []
        for name, scale_name, k in zip(
            ("w13_weight", "w2_weight"), scale_names, (512, 256)
        ):
            weight = torch.empty((2, 512, k // 2), dtype=torch.int8, device="meta")
            scale = torch.empty((2, 512, k // 32), dtype=torch.uint8, device="meta")
            experts.register_parameter(
                name, torch.nn.Parameter(weight, requires_grad=False)
            )
            experts.register_parameter(
                scale_name, torch.nn.Parameter(scale, requires_grad=False)
            )
            transformed.append(
                (
                    torch.empty(
                        (2, 2, k // 128, 16384), dtype=torch.int8, device="meta"
                    ),
                    torch.empty_like(scale),
                    torch.empty((2,), dtype=torch.float32, device="meta"),
                )
            )
        dg.transform_weights_for_fp8_mxfp4_mega_moe_sm90 = MagicMock(
            return_value=transformed
        )
        ranks = [0, 1, 2, 3]
        group = SimpleNamespace(ranks=ranks, device_group=object())
        from sglang.srt.environ import envs

        with (
            patch.dict(sys.modules, {"deep_gemm": dg}),
            patch.object(mega_moe, "_device_sm", 90),
            patch.object(mega_moe_sm90, "_device_sm", 90),
            get_parallel().override(moe_ep_group=group, attn_cp_group=group),
            envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(64),
        ):
            for _ in range(2):
                mega_moe_sm90.build_sm90_fp4_mega_moe_experts_weights(experts)
            self.assertTrue(mega_moe_sm90.is_sm90_fp4_mega_moe_available(experts))
            for rows in (0, 32):
                out = mega_moe.run_mega_routed_experts(
                    experts,
                    torch.empty((rows, 512)),
                    torch.empty((rows, 2), dtype=torch.int64),
                    torch.empty((rows, 2), dtype=torch.float32),
                    top_k=2,
                    num_tokens=rows,
                    hidden_size=512,
                    intermediate_size=256,
                    routed_scaling_factor=2.5,
                    forward_batch=SimpleNamespace(
                        attn_cp_metadata=SimpleNamespace(
                            per_rank_actual_token=[0, 16, 32, 24],
                        ),
                    ),
                )
                self.assertEqual(out.shape, (rows, 512))
                call = dg.fp8_mxfp4_mega_moe.call_args
                self.assertIs(call.args[3], buf)
                self.assertEqual(
                    call.kwargs, {"activation_clamp": None, "num_tokens_bound": 32}
                )
                self.assertEqual(
                    dg.mega_moe_pre_dispatch_sm90.call_args.kwargs[
                        "routed_scaling_factor"
                    ],
                    2.5,
                )
                for triple, repacked in zip(call.args[1:3], transformed):
                    for param, expected in zip(triple, repacked):
                        self.assertTrue(torch._C._is_alias_of(param, expected))
        dg.transform_weights_for_mega_moe_sm90_fp4.assert_not_called()
        dg.get_symm_buffer_for_mega_moe.assert_not_called()
        dg.get_symm_buffer_for_sm90_mega_moe.assert_called_once()
        self.assertTrue(
            dg.get_symm_buffer_for_sm90_mega_moe.call_args.kwargs["use_fp8_fp4"]
        )
        transform = dg.transform_weights_for_fp8_mxfp4_mega_moe_sm90
        transform.assert_called_once()
        self.assertEqual(transform.call_args.kwargs, {"layout": "tiled"})
        self.assertFalse(hasattr(experts, "mega_l1_weights"))
        self.assertFalse(hasattr(experts, "mega_l2_weights"))
        params = dict(experts.named_parameters())
        for name, repacked in zip(("w13_mega_scale_2", "w2_mega_scale_2"), transformed):
            self.assertTrue(torch._C._is_alias_of(params[name], repacked[2]))

    def test_sm90_fused_fp4_dp_bound_uses_physical_rows(self):
        group = SimpleNamespace(ranks=[0, 1, 2, 3])
        parallel = SimpleNamespace(
            moe_ep_group=group,
            tp_group=group,
            attn_tp_size=1,
            attn_cp_size=1,
            attn_dp_size=4,
            moe_ep_size=4,
        )
        batch = SimpleNamespace(
            attn_cp_metadata=None,
            global_num_tokens_cpu=[1, 8, 24, 16],
            global_num_tokens_padded_cpu=[32] * 4,
        )
        bound = mega_moe._get_sm90_fused_fp4_peer_bound
        self.assertEqual(bound(parallel, batch, 32), 32)
        parallel.tp_group = SimpleNamespace(ranks=[0, 1, 2, 3, 4, 5, 6, 7])
        self.assertIsNone(bound(parallel, batch, 32))

    def test_sm90_fp4_rejects_old_api_and_fp4_activations(self):
        dg = ModuleType("deep_gemm")
        dg.fp8_fp4_mega_moe = MagicMock()  # SM100 symbol alone is insufficient.
        experts = SimpleNamespace(_mega_moe_sm90_fp4_weights=True)
        with (
            patch.dict(sys.modules, {"deep_gemm": dg}),
            patch.object(mega_moe_sm90, "_device_sm", 90),
        ):
            self.assertFalse(mega_moe_sm90.is_sm90_fp4_mega_moe_available(experts))
            with self.assertRaisesRegex(RuntimeError, "DeepGEMM PR #53"):
                mega_moe_sm90.build_sm90_fp4_mega_moe_experts_weights(experts)
            experts._mega_moe_w4a4 = True
            with self.assertRaisesRegex(ValueError, "not FP4 activations"):
                mega_moe_sm90.build_sm90_fp4_mega_moe_experts_weights(experts)

    def test_sm90_fp4_local_rows_empty_rank_and_graph_buffer_reuse(self):
        dg = self.deep_gemm
        self.max_num_sms.return_value = None
        buf = SimpleNamespace(
            x=object(), x_sf=object(), topk_idx=object(), topk_weights=object()
        )
        dg.get_symm_buffer_for_mega_moe = MagicMock(return_value=buf)
        dg.mega_moe_pre_dispatch_sm90 = MagicMock()
        dg.transform_weights_for_mega_moe_sm90_fp4 = MagicMock()
        dg.fp8_fp4_mega_moe = MagicMock(side_effect=lambda y, *_a, **_k: y.fill_(7))
        dg.fp8_mega_moe = MagicMock(side_effect=lambda y, *_a, **_k: y.fill_(5))
        experts = SimpleNamespace(
            num_experts=8,
            _mega_moe_nvfp4=False,
            _mega_moe_w4a4=False,
            _mega_moe_weights_built=True,
            _mega_moe_sm90_fp4_weights=True,
            w13_weight=torch.empty((1, 1, 1), dtype=torch.int8),
            mega_l1_weights=(torch.empty((1, 1, 1)), None),
            mega_l2_weights=(torch.empty((1, 1, 1)), None),
        )
        from sglang.srt.environ import envs

        with (
            patch.dict(sys.modules, {"deep_gemm": dg}),
            patch.object(mega_moe, "_device_sm", 90),
            get_parallel().override(
                moe_ep_group=SimpleNamespace(device_group=object())
            ),
            envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(8),
        ):
            # Zero rows must still enter both distributed kernels. Physical
            # graph buckets are passed intact; logical pad ids remain -1.
            for rows in (0, 2, 8, 2):
                ids = torch.full((rows, 2), -1, dtype=torch.int64)
                hidden = torch.zeros((rows * 2, 128), dtype=torch.bfloat16)[::2]
                out = mega_moe.run_mega_routed_experts(
                    experts,
                    hidden,
                    ids,
                    torch.zeros((rows, 2), dtype=torch.bfloat16),
                    hidden_size=128,
                    intermediate_size=128,
                    top_k=2,
                    num_tokens=rows,
                    activation_clamp=10.0,
                    routed_scaling_factor=1.5,
                )
                self.assertEqual(out.shape, (rows, 128))
                self.assertTrue(torch.equal(out, torch.full_like(out, 7)))
                pre = dg.mega_moe_pre_dispatch_sm90.call_args
                self.assertEqual(pre.kwargs["num_tokens"], rows)
                self.assertEqual(pre.kwargs["group_size"], 128)
                self.assertEqual(pre.kwargs["routed_scaling_factor"], 1.5)
                self.assertTrue(pre.args[0].is_contiguous())
                self.assertTrue(torch.equal(pre.args[0], hidden))
                self.assertTrue(torch.equal(pre.args[1], ids.to(torch.int32)))
                self.assertEqual(
                    dg.fp8_fp4_mega_moe.call_args.kwargs,
                    {
                        "recipe": (1, 1, 32),
                        "activation": "swiglu",
                        "activation_clamp": 10.0,
                        "fast_math": True,
                    },
                )
                self.assertEqual(
                    dg.fp8_fp4_mega_moe.call_args.args[0].shape[0], max(rows, 1)
                )
            dg.get_symm_buffer_for_mega_moe.assert_called_once()
            experts._mega_moe_sm90_fp4_weights = False
            out = mega_moe.run_mega_routed_experts(
                experts,
                torch.zeros((2, 128), dtype=torch.bfloat16),
                torch.zeros((2, 2), dtype=torch.int64),
                torch.ones((2, 2)),
                hidden_size=128,
                intermediate_size=128,
                top_k=2,
                num_tokens=2,
            )
            self.assertTrue(torch.equal(out, torch.full_like(out, 5)))
            self.assertEqual(
                dg.fp8_mega_moe.call_args.kwargs["recipe"], (128, 128, 128)
            )

    def test_sm90_fp4_cp_local_budget_and_capture_overflow(self):
        """A CP shard fits independently; a larger captured bucket cannot fall back."""
        from sglang.srt.environ import envs

        dg = self.deep_gemm
        dg.fp8_fp4_mega_moe = MagicMock()
        dg.mega_moe_pre_dispatch_sm90 = MagicMock()
        dg.transform_weights_for_mega_moe_sm90_fp4 = MagicMock()
        moe = SimpleNamespace(
            experts=SimpleNamespace(
                _mega_moe_weights_built=True, _mega_moe_sm90_fp4_weights=True
            )
        )
        with (
            patch.dict(sys.modules, {"deep_gemm": dg}),
            patch.object(mega_moe, "_device_sm", 90),
            patch.object(mega_moe_sm90, "_device_sm", 90),
            patch.object(mega_moe, "get_dp_global_num_tokens", return_value=[32] * 4),
            get_flags().moe.override(a2a_backend=MoeA2ABackend.MEGAMOE),
            envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(8),
        ):
            with (
                patch.object(mega_moe, "get_is_capture_mode", return_value=False),
                patch.object(mega_moe, "is_dsa_enable_prefill_cp", return_value=True),
            ):
                self.assertTrue(
                    mega_moe.should_use_mega_moe(moe, torch.empty((8, 128)))
                )
            with patch.object(mega_moe, "get_is_capture_mode", return_value=True):
                self.assertTrue(
                    mega_moe.should_use_mega_moe(moe, torch.empty((8, 128)))
                )
                with self.assertRaisesRegex(
                    RuntimeError, "fallback would use repacked"
                ):
                    mega_moe.should_use_mega_moe(moe, torch.empty((9, 128)))

    def test_mxf4_pre_dispatch_uses_typed_api(self):
        deep_gemm = ModuleType("deep_gemm")
        deep_gemm.mega_moe_pre_dispatch = MagicMock()
        deep_gemm.fp8_fp4_mega_moe = MagicMock()
        buffer = SimpleNamespace(
            x=object(),
            x_sf=object(),
            topk_idx=object(),
            topk_weights=object(),
        )
        experts = SimpleNamespace(
            num_experts=8,
            mega_l1_weights=object(),
            mega_l2_weights=object(),
            should_fuse_routed_scaling_factor_in_topk=True,
            moe_runner_config=SimpleNamespace(swiglu_limit=None),
            uses_expert_location=False,
            _mega_moe_weights_built=True,
            _mega_moe_nvfp4=False,
        )
        topk_output = SimpleNamespace(
            topk_ids=torch.tensor([[0, 1]]),
            topk_weights=torch.tensor([[0.6, 0.4]]),
        )
        moe = SimpleNamespace(
            config=SimpleNamespace(
                hidden_size=4,
                num_experts_per_tok=2,
                moe_intermediate_size=8,
                swiglu_limit=None,
            ),
            experts=experts,
            gate=MagicMock(
                return_value=torch.empty((1, 8)), e_score_correction_bias_vl=None
            ),
            topk=MagicMock(return_value=topk_output),
            is_hash=False,
            num_fused_shared_experts=0,
            layer_id=0,
            routed_scaling_factor=1.0,
            routed_scaling_factor_fused_in_topk=True,
            mega_shared_l1_weights=None,
            mega_shared_l2_weights=None,
        )

        with (
            patch.dict(sys.modules, {"deep_gemm": deep_gemm}),
            patch.object(mega_moe, "_device_sm", 100),
            patch.object(mega_moe, "_mega_moe_mma_type", return_value="mxf4xmxf4"),
            patch.object(
                mega_moe,
                "_get_mega_moe_symm_buffer",
                return_value=buffer,
            ),
            patch.object(
                mega_moe,
                "_configure_mega_moe_deep_gemm_num_sms",
                return_value=nullcontext(),
            ),
            # Toy shapes.
            patch.object(mega_moe, "check_mega_moe_shapes"),
            get_parallel().override(
                moe_ep_group=SimpleNamespace(device_group=object())
            ),
        ):
            mega_moe._run_mega_routed(
                moe,
                torch.zeros((1, 4)),
                forward_batch=None,
                input_ids_global=None,
                num_tokens=1,
            )

        self.assertTrue(deep_gemm.mega_moe_pre_dispatch.called)
        call = deep_gemm.mega_moe_pre_dispatch.call_args
        self.assertEqual(call.kwargs.get("mma_type"), "mxf4xmxf4")
        self.assertNotIn("use_fp4_acts", call.kwargs)

    def test_run_mega_routed_experts_generic_entry(self):
        deep_gemm = ModuleType("deep_gemm")
        deep_gemm.fp8_fp4_mega_moe = MagicMock()
        buffer = SimpleNamespace(
            x=object(),
            x_sf=object(),
            topk_idx=object(),
            topk_weights=object(),
        )
        experts = SimpleNamespace(
            num_experts=8,
            mega_l1_weights=object(),
            mega_l2_weights=object(),
            _mega_moe_weights_built=True,
            _mega_moe_nvfp4=False,
        )
        hidden_states = torch.zeros((3, 4), dtype=torch.bfloat16)
        topk_ids = torch.tensor([[0, 1], [2, 3], [4, 5]], dtype=torch.int64)
        topk_weights = torch.full((3, 2), 0.5, dtype=torch.bfloat16)

        with (
            patch.dict(sys.modules, {"deep_gemm": deep_gemm}),
            patch.object(mega_moe, "_device_sm", 100),
            patch.object(mega_moe, "_mega_moe_mma_type", return_value="fp8xfp4"),
            patch.object(mega_moe, "mega_moe_pre_dispatch") as pre_dispatch,
            patch.object(
                mega_moe, "_get_mega_moe_symm_buffer", return_value=buffer
            ) as get_buffer,
            patch.object(
                mega_moe,
                "_configure_mega_moe_deep_gemm_num_sms",
                return_value=nullcontext(),
            ),
            # Toy shapes.
            patch.object(mega_moe, "check_mega_moe_shapes"),
            patch(
                "sglang.srt.runtime_context.get_parallel",
                return_value=SimpleNamespace(
                    moe_ep_group=SimpleNamespace(device_group=object())
                ),
            ),
        ):
            out = mega_moe.run_mega_routed_experts(
                experts,
                hidden_states,
                topk_ids,
                topk_weights,
                hidden_size=4,
                intermediate_size=8,
                top_k=2,
                num_tokens=3,
                activation_clamp=7.0,
                routed_scaling_factor=1.0,
            )
            mega_call = deep_gemm.fp8_fp4_mega_moe.call_args
            eplb_load_row = torch.zeros(4, dtype=torch.int32)
            mega_moe.run_mega_routed_experts(
                experts,
                hidden_states,
                topk_ids,
                topk_weights,
                hidden_size=4,
                intermediate_size=8,
                top_k=2,
                num_tokens=3,
                eplb_load_row=eplb_load_row,
            )
            self.assertIs(
                deep_gemm.fp8_fp4_mega_moe.call_args.kwargs[
                    "cumulative_local_expert_recv_stats"
                ],
                eplb_load_row,
            )

        self.assertEqual(out.shape, (3, 4))
        self.assertEqual(out.dtype, torch.bfloat16)
        buf_call = get_buffer.call_args
        self.assertEqual(buf_call.kwargs.get("num_topk"), 2)
        self.assertEqual(buf_call.kwargs.get("hidden"), 4)
        self.assertEqual(buf_call.kwargs.get("intermediate_hidden"), 8)
        # The kernel wants int32 ids and fp32 weights regardless of the router dtype.
        ids_arg, weights_arg = pre_dispatch.call_args.args[1:3]
        self.assertEqual(ids_arg.dtype, torch.int32)
        self.assertEqual(weights_arg.dtype, torch.float32)
        self.assertIs(mega_call.args[1], experts.mega_l1_weights)
        self.assertIs(mega_call.args[2], experts.mega_l2_weights)
        self.assertEqual(mega_call.kwargs.get("activation_clamp"), 7.0)
        self.assertNotIn("cumulative_local_expert_recv_stats", mega_call.kwargs)

    def test_eplb_load_row_asks_the_recorder_for_this_ranks_slice(self):
        row = torch.zeros(2, dtype=torch.int32)
        recorder = MagicMock()
        recorder.get_current_pass_local_count_buffer.return_value = row
        group = SimpleNamespace(size=lambda: 4, rank=lambda: 2)
        parallel = SimpleNamespace(moe_ep_group=SimpleNamespace(device_group=group))
        moe = SimpleNamespace(
            experts=SimpleNamespace(num_experts=8), num_fused_shared_experts=0
        )
        with (
            patch.object(
                mega_moe,
                "get_global_expert_distribution_recorder",
                return_value=recorder,
            ),
            patch("sglang.srt.runtime_context.get_parallel", return_value=parallel),
            patch.object(mega_moe, "_device_sm", 100),
            patch.object(mega_moe, "_mega_moe_mma_type", return_value="fp8xfp4"),
        ):
            self.assertIs(mega_moe._local_eplb_load_row(moe), row)
            recorder.get_current_pass_local_count_buffer.assert_called_once_with(
                num_experts=8, ep_rank=2, ep_size=4
            )
            for name, value in (
                ("_device_sm", 90),
                ("_mega_moe_mma_type", lambda experts: "mxf4xmxf4"),
            ):
                with patch.object(mega_moe, name, value):
                    self.assertIsNone(mega_moe._local_eplb_load_row(moe))
            shared = SimpleNamespace(experts=moe.experts, num_fused_shared_experts=1)
            self.assertIsNone(mega_moe._local_eplb_load_row(shared))

    def test_v41_megamoe_selects_image_bias_on_local_rows(self):
        """Image rows must retain their router bias after attention-TP sharding.

        Equal logits make the two biases select disjoint experts. A numerical
        expert boundary exposes accidentally routing image rows as text, and
        padded rows must contribute nothing.
        """
        config = get_context().override_server_args(
            model_path="dummy",
            enable_waterfill=False,
            ep_dispatch_algorithm=None,
            enable_eplb=False,
        )
        config.install()
        self.addCleanup(config.restore)
        for fused_shared in (0, 1):
            for scale_in_topk in (False, True):
                with self.subTest(
                    fused_shared=fused_shared, scale_in_topk=scale_in_topk
                ):
                    moe = self._v41_moe(fused_shared, scale_in_topk)
                    ids = torch.tensor([7, 99, 99])
                    hidden = torch.ones((3, 4))
                    batch = SimpleNamespace(
                        moe_num_token_non_padded=lambda: torch.tensor(
                            2, dtype=torch.int32
                        )
                    )

                    def run_experts(_experts, x, topk_ids, weights, **kwargs):
                        # Routed experts multiply x by their physical ID + 1;
                        # the rank-1 shared slot (ID 5) is an identity expert.
                        factors = (topk_ids + 1).float()
                        factors[topk_ids == 5] = 1.0
                        self.assertTrue((topk_ids[2] == -1).all())
                        return x * (
                            (factors * weights).sum(-1, keepdim=True)
                            * kwargs["routed_scaling_factor"]
                        )

                    with (
                        get_flags().moe.override(a2a_backend=MoeA2ABackend.MEGAMOE),
                        get_parallel().override(
                            tp_size=2,
                            tp_rank=1,
                            attn_tp_size=2,
                            attn_tp_rank=1,
                            moe_ep_size=2,
                            moe_ep_rank=1,
                            moe_tp_size=1,
                            moe_tp_rank=0,
                        ),
                        forward_context(ForwardContext(None), forward_batch=batch),
                        patch.object(mega_moe, "run_mega_routed_experts", run_experts),
                        patch.object(mega_moe, "_mega_moe_buffer"),
                        # The fused padded-row fill requires Triton/GPU.
                        patch(
                            "sglang.srt.multimodal.dsv41.vl_routing.is_cuda",
                            return_value=False,
                        ),
                        patch.object(topk_module, "_is_cuda", False),
                        patch.object(
                            topk_module, "_can_fuse_padded_region", return_value=False
                        ),
                    ):
                        out = mega_moe._run_mega_routed(
                            moe, hidden, batch, ids, num_tokens=3
                        )
                        text_out = mega_moe._run_mega_routed(
                            moe, hidden, batch, None, num_tokens=3
                        )
                    # Text selects logical 0/1; image selects logical 2/3. With
                    # a shared slot, rank-1 routed IDs shift by one (2/3 -> 3/4).
                    expected = torch.tensor(
                        [3.0 + fused_shared, 7.0 + 3.0 * fused_shared, 0.0]
                    )[:, None].expand_as(hidden)
                    torch.testing.assert_close(out, expected)
                    text_expected = torch.tensor(
                        [3.0 + fused_shared, 3.0 + fused_shared, 0.0]
                    )[:, None].expand_as(hidden)
                    torch.testing.assert_close(text_out, text_expected)

    def test_v41_megamoe_empty_rank_still_participates(self):
        """An idle DP rank must reach A2A combine without running its router."""
        moe = self._v41_moe(0, False)
        hidden = torch.empty((0, 4))

        def run_experts(_experts, x, ids, weights, **kwargs):
            self.assertIsNone(ids)
            self.assertIsNone(weights)
            # The collective boundary owns the result even on an idle rank.
            return x.new_empty((0, kwargs["hidden_size"]))

        with (
            patch.object(mega_moe, "run_mega_routed_experts", run_experts),
            patch.object(mega_moe, "_mega_moe_buffer"),
        ):
            out = mega_moe._run_mega_routed(
                moe, hidden, None, torch.empty(0, dtype=torch.long), num_tokens=0
            )
        self.assertEqual(out.shape, (0, 4))
        moe.gate.assert_not_called()

    @staticmethod
    def _mega_gate_reference(x, weight, top_k, **kwargs):
        unmasked = x if kwargs["mask"] is None else x[kwargs["mask"]]
        if not torch.isfinite(unmasked).all():
            raise ValueError("MegaGate rejects nonfinite scores on unmasked rows")
        scores = torch.log1p(torch.exp(x.float() @ weight.float().T)).sqrt()
        if kwargs["unmapped_topk_idx"] is not None:
            ids = kwargs["unmapped_topk_idx"]
        else:
            bias = kwargs["bias"]
            if kwargs["image_bias"] is not None:
                bias = torch.where(
                    kwargs["image_token_mask"][:, None], kwargs["image_bias"], bias
                )
            ids = (scores + bias).topk(top_k, dim=-1).indices
        weights = scores.gather(1, ids)
        weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)
        weights = weights * kwargs["routed_scaling_factor"]
        if kwargs["to_physical_map"] is not None:
            physical_map, count = kwargs["to_physical_map"], kwargs["logical_count"]
            assert physical_map.dtype == count.dtype == torch.int32
            token = torch.arange(ids.shape[0])[:, None]
            replica = (kwargs["ep_rank"] + token * 23333) % count[ids]
            ids = physical_map[ids, replica]
        if kwargs["mask"] is not None:
            weights = weights.masked_fill(~kwargs["mask"][:, None], 0)
            ids = ids.masked_fill(~kwargs["mask"][:, None], -1)
        kwargs["out"][0].copy_(ids)
        kwargs["out"][1].copy_(weights)

    def test_sm90_pre_dispatch_reused_only_when_explicitly_ready(self):
        dg = self.deep_gemm
        dg.mega_moe_pre_dispatch_sm90 = MagicMock()
        dg.fp8_mega_moe = MagicMock()
        experts = SimpleNamespace(mega_l1_weights=None, mega_l2_weights=None)
        hidden = torch.empty((2, 256), dtype=torch.bfloat16)
        ids = torch.zeros((2, 2), dtype=torch.int64)
        weights = torch.ones((2, 2))
        buf = SimpleNamespace(
            x=hidden, x_sf=weights, topk_idx=ids, topk_weights=weights
        )
        with patch.dict(sys.modules, {"deep_gemm": dg}):
            for ready in (False, True):
                dg.mega_moe_pre_dispatch_sm90.reset_mock()
                mega_moe_sm90.run_sm90_mega_routed(
                    experts,
                    hidden,
                    ids,
                    weights,
                    buf,
                    2,
                    hidden_size=256,
                    pre_dispatch_in_buffer=ready,
                )
                self.assertEqual(
                    dg.mega_moe_pre_dispatch_sm90.call_count, int(not ready)
                )
        self.assertEqual(dg.fp8_mega_moe.call_count, 2)

    def _mega_gate_moe(self, scale_in_topk=False, hash_routing=False):
        moe = self._v41_moe(0, scale_in_topk)
        moe.config.model_type = "deepseek_v41"
        moe.config.hidden_size = 256
        moe.gate.weight = torch.zeros((8, 256), dtype=torch.bfloat16)
        moe.gate.e_score_correction_bias = torch.tensor(
            [4.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        )
        moe.gate.e_score_correction_bias_vl = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 4.0]
        )
        moe.topk.topk_config.sqrtsoftplus_log1p = True
        moe.topk.enable_waterfill = False
        moe.mega_gate_supported = True
        if hash_routing:
            moe.is_hash = True
            moe.gate.e_score_correction_bias = None
            moe.topk = SimpleNamespace(
                enable_waterfill=False,
                topk=2,
                num_shared_topk_slots=0,
                routed_scaling_factor=2.0,
                apply_routed_scaling_factor_on_output=scale_in_topk,
                score_func="sqrtsoftplus",
                tid2eid=torch.tensor([[6, 7]] * 100, dtype=torch.int32),
            )
        return moe

    @contextmanager
    def _mega_gate_env(self):
        deep_gemm = ModuleType("deep_gemm")
        deep_gemm.bf16_mega_gate = self._mega_gate_reference
        with ExitStack() as stack:
            stack.enter_context(
                get_context().override_server_args(
                    model_path="dummy", enable_deterministic_inference=False
                )
            )
            stack.enter_context(get_parallel().override(moe_ep_rank=0))
            stack.enter_context(patch.dict(sys.modules, {"deep_gemm": deep_gemm}))
            stack.enter_context(patch.object(topk_module, "_is_cuda", True))
            stack.enter_context(
                patch.object(topk_module, "_can_fuse_padded_region", return_value=False)
            )
            stack.enter_context(
                patch.object(
                    mega_gate_runtime,
                    "get_moe_a2a_backend",
                    return_value=SimpleNamespace(is_megamoe=lambda: True),
                )
            )
            yield

    def test_mega_gate_admission_falls_back_for_unsupported_routers(self):
        moe = self._mega_gate_moe()
        supported = mega_gate_runtime.mega_gate_supported
        with (
            self._mega_gate_env(),
            patch.object(mega_gate_runtime, "_device_sm", 100),
        ):
            self.assertTrue(supported(moe))
            self.assertTrue(supported(self._mega_gate_moe(hash_routing=True)))
            with patch.object(mega_gate_runtime, "_device_sm", 90):
                with patch.object(
                    mega_gate_runtime, "_sm90_mega_gate_available", return_value=False
                ):
                    self.assertFalse(supported(moe))
                with patch.object(
                    mega_gate_runtime, "_sm90_mega_gate_available", return_value=True
                ):
                    self.assertTrue(supported(moe))
            with patch.object(moe.topk.topk_config, "scoring_func", "sigmoid"):
                self.assertFalse(supported(moe))
            with patch.object(moe, "num_fused_shared_experts", 1):
                self.assertFalse(supported(moe))
            with get_exec().deterministic.override(enable_deterministic_inference=True):
                self.assertFalse(supported(moe))

            hidden = torch.zeros((32, 256), dtype=torch.bfloat16)
            use = mega_gate_runtime.should_use_mega_gate
            decode = SimpleNamespace(forward_mode=ForwardMode.DECODE)
            with envs.SGLANG_OPT_DEEPGEMM_MEGA_GATE.override(False):
                self.assertFalse(use(moe, hidden, decode))
            with envs.SGLANG_OPT_DEEPGEMM_MEGA_GATE.override(True):
                with patch.object(
                    mega_gate_runtime,
                    "get_moe_a2a_backend",
                    return_value=SimpleNamespace(is_megamoe=lambda: False),
                ):
                    self.assertFalse(use(moe, hidden, decode))
                self.assertTrue(use(moe, hidden, decode))
                for mode in (ForwardMode.TARGET_VERIFY, ForwardMode.EXTEND):
                    self.assertTrue(
                        use(moe, hidden, SimpleNamespace(forward_mode=mode))
                    )
                self.assertFalse(
                    use(
                        moe,
                        hidden,
                        SimpleNamespace(forward_mode=ForwardMode.DRAFT_EXTEND_V2),
                    )
                )
                self.assertFalse(use(moe, hidden.float(), decode))
                with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(
                    16
                ):
                    self.assertFalse(use(moe, hidden, decode))
                self.assertFalse(use(moe, hidden, None))

    def test_mega_gate_routes_vision_hash_and_padding(self):
        for is_hash in (False, True):
            for scale_in_topk in (False, True):
                for in_buffer in (False, True):
                    with self.subTest(
                        is_hash=is_hash,
                        scale_in_topk=scale_in_topk,
                        in_buffer=in_buffer,
                    ):
                        moe = self._mega_gate_moe(scale_in_topk, is_hash)
                        hidden = torch.ones((4, 256), dtype=torch.bfloat16)
                        hidden[3:] = float("nan")
                        input_ids = torch.tensor([7, 99, 7, 1000])
                        buf = SimpleNamespace(
                            topk_idx=torch.full((8, 2), 5, dtype=torch.int64),
                            topk_weights=torch.full((8, 2), 9.0),
                        )
                        with (
                            self._mega_gate_env(),
                            patch.object(
                                moe.topk,
                                "routing_inputs",
                                return_value=(torch.tensor([3]), None),
                                create=True,
                            ),
                        ):
                            routing = mega_gate_runtime.run_mega_gate(
                                moe, hidden, input_ids, buf if in_buffer else None
                            )
                        self.assertEqual(routing.in_buffer, in_buffer)
                        if in_buffer:
                            ids, weights = buf.topk_idx[:4], buf.topk_weights[:4]
                            self.assertEqual(routing.routed_scaling_factor, 1.0)
                            self.assertTrue((buf.topk_idx[4:] == 5).all())
                            scale = 2.0
                        else:
                            ids, weights = routing.topk_ids, routing.topk_weights
                            self.assertEqual(
                                routing.routed_scaling_factor,
                                1.0 if scale_in_topk else 2.0,
                            )
                            scale = 2.0 if scale_in_topk else 1.0
                        image = [6, 7] if is_hash else [7, 6]
                        text = [6, 7] if is_hash else [0, 1]
                        torch.testing.assert_close(
                            ids,
                            torch.tensor([text, image, text, [-1, -1]]),
                        )
                        torch.testing.assert_close(
                            weights,
                            torch.tensor([[0.5 * scale] * 2] * 3 + [[0.0, 0.0]]),
                        )

    def test_mega_gate_row_masks_rebuilt_inside_graph_capture(self):
        # The decoder replay tail captures after eager warm-ups in the same forward.
        bound = torch.tensor([3], dtype=torch.int32)
        forward_batch = SimpleNamespace()

        def masks(capturing):
            with patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=capturing
            ):
                return mega_gate_runtime._gate_row_masks(
                    None, 4, bound, None, "cpu", forward_batch
                )[0]

        with (
            envs.SGLANG_OPT_DEEPGEMM_MEGA_GATE.override(True),
            patch.object(
                mega_gate_runtime,
                "get_moe_a2a_backend",
                return_value=MoeA2ABackend.MEGAMOE,
            ),
            mega_gate_runtime.mega_gate_forward_scope(forward_batch),
        ):
            eager = masks(False)
            self.assertIs(masks(False), eager)
            captured = masks(True)
            self.assertIsNot(captured, eager)
            self.assertIs(masks(True), captured)
        torch.testing.assert_close(captured, torch.tensor([True, True, True, False]))

    def test_mega_gate_maps_eplb_in_kernel_and_records_from_buffer(self):
        moe = self._mega_gate_moe()
        hidden = torch.ones((4, 256), dtype=torch.bfloat16)
        hidden[2:] = float("nan")
        dispatch_info = ExpertLocationDispatchInfo(
            ep_dispatch_algorithm="static",
            partial_logical_to_rank_dispatch_physical_map=torch.tensor(
                [9, 8, 7, 6, 5, 4, 3, 2]
            ),
            partial_logical_to_all_physical_map=None,
            partial_logical_to_all_physical_map_num_valid=None,
            num_physical_experts=10,
        )
        recorded = []
        recorder = SimpleNamespace(
            on_select_experts=lambda **kw: recorded.append(kw["topk_ids"].clone())
        )
        buf = SimpleNamespace(
            topk_idx=torch.zeros((8, 2), dtype=torch.int64),
            topk_weights=torch.zeros((8, 2)),
        )
        with (
            self._mega_gate_env(),
            patch.object(
                mega_gate_runtime,
                "get_global_expert_distribution_recorder",
                return_value=recorder,
            ),
            patch.object(
                moe.topk,
                "routing_inputs",
                return_value=(torch.tensor([2]), dispatch_info),
            ),
        ):
            routing = mega_gate_runtime.run_mega_gate(
                moe, hidden, torch.tensor([7, 99, 1000, 1000]), buf
            )
        self.assertTrue(routing.in_buffer)
        torch.testing.assert_close(
            buf.topk_idx[:4],
            torch.tensor([[9, 8], [2, 3], [-1, -1], [-1, -1]]),
        )
        self.assertTrue((buf.topk_weights[2:4] == 0).all())
        self.assertEqual(len(recorded), 1)
        torch.testing.assert_close(recorded[0], buf.topk_idx[:4])
        for algorithm in ("lp", "fake"):
            with patch.object(
                moe.topk,
                "routing_inputs",
                return_value=(None, SimpleNamespace(ep_dispatch_algorithm=algorithm)),
            ):
                self.assertIsNone(
                    mega_gate_runtime.run_mega_gate(moe, hidden, None, buf)
                )

    @staticmethod
    def _v41_moe(fused_shared, scale_in_topk):
        with (
            get_context().override_server_args(),
            get_model().override(
                shared_experts=SharedExpertsConfig(
                    num_fused_shared_experts=fused_shared
                )
            ),
        ):
            return SimpleNamespace(
                config=SimpleNamespace(
                    hidden_size=4,
                    num_experts_per_tok=2,
                    moe_intermediate_size=8,
                    image_token_id=99,
                ),
                experts=SimpleNamespace(
                    should_fuse_routed_scaling_factor_in_topk=scale_in_topk,
                    moe_runner_config=SimpleNamespace(swiglu_limit=None),
                ),
                gate=MagicMock(
                    return_value=torch.zeros((3, 4)),
                    e_score_correction_bias=torch.tensor([4.0, 3.0, 0.0, 0.0]),
                    e_score_correction_bias_vl=torch.tensor([0.0, 0.0, 3.0, 4.0]),
                ),
                topk=TopK(
                    top_k=2,
                    layer_id=0,
                    scoring_func="sqrtsoftplus",
                    renormalize=True,
                    routed_scaling_factor=2.0,
                    apply_routed_scaling_factor_on_output=scale_in_topk,
                ),
                is_hash=False,
                num_fused_shared_experts=fused_shared,
                layer_id=0,
                routed_scaling_factor=2.0,
                routed_scaling_factor_fused_in_topk=scale_in_topk,
                mega_shared_l1_weights=None,
                mega_shared_l2_weights=None,
            )

    def test_shape_check_uses_pinned_fp8_fp4_alignment(self):
        # Packed SF groups need 128 elements, not a 16-byte token SF row.
        mega_moe.check_mega_moe_shapes(2048, 768, "fp8xfp4")
        mega_moe.check_mega_moe_shapes(5120, 2304, "fp8xfp4")
        mega_moe.check_mega_moe_shapes(512, 128, "fp8xfp4")
        with self.assertRaisesRegex(ValueError, "intermediate_size.*multiple of 128"):
            mega_moe.check_mega_moe_shapes(2048, 736, "fp8xfp4")
        with self.assertRaisesRegex(ValueError, "hidden_size.*multiple of 512"):
            mega_moe.check_mega_moe_shapes(2016, 768, "fp8xfp4")
        with self.assertRaisesRegex(ValueError, "hidden_size.*multiple of 512"):
            mega_moe.check_mega_moe_shapes(256, 128, "fp8xfp4")
        mega_moe.check_mega_moe_shapes(4096, 1536, "fp8xfp4")
        mega_moe.check_mega_moe_shapes(4096, 1024, "mxf4xmxf4")
        # 768 is a multiple of 256, so the NVFP4 (g16) rule accepts it.
        mega_moe.check_mega_moe_shapes(2048, 768, "nvfp4xnvfp4")
        with self.assertRaisesRegex(ValueError, "intermediate_size.*multiple of 256"):
            mega_moe.check_mega_moe_shapes(2048, 384, "nvfp4xnvfp4")

    def test_shape_check_mxf4_takes_intermediate_multiples_of_128(self):
        # The MXFP4 intermediate SFs are MN-major like fp8xfp4's, so DeepSeek-V4.1-Flash's
        # 2304 (not a multiple of 512) is accepted; the input SF rows still need hidden % 512.
        mega_moe.check_mega_moe_shapes(5120, 2304, "mxf4xmxf4")
        mega_moe.check_mega_moe_shapes(512, 128, "mxf4xmxf4")
        with self.assertRaisesRegex(ValueError, "intermediate_size.*multiple of 128"):
            mega_moe.check_mega_moe_shapes(5120, 2240, "mxf4xmxf4")
        with self.assertRaisesRegex(ValueError, "hidden_size.*multiple of 512"):
            mega_moe.check_mega_moe_shapes(4864, 2304, "mxf4xmxf4")

    def test_mxf4_l1_uses_packed_gate_up_interleave(self):
        source = torch.arange(32).reshape(1, 32)
        expected = torch.tensor(
            [
                0,
                2,
                4,
                6,
                8,
                10,
                12,
                14,
                16,
                18,
                20,
                22,
                24,
                26,
                28,
                30,
                1,
                3,
                5,
                7,
                9,
                11,
                13,
                15,
                17,
                19,
                21,
                23,
                25,
                27,
                29,
                31,
            ]
        ).reshape(1, 32)

        actual = mega_moe._interleave_mega_moe_gate_up(source, gran=16)

        torch.testing.assert_close(actual, expected)

    def test_draft_layers_keep_their_own_w4a4_choice(self):
        """Draft MegaMoE layers must not follow the target's MMA type once built.

        The draft forward runs outside draft_model_build_scope, so a layer that
        re-read the global flag would pair draft weights with the wrong kernel.
        """
        for target_flag, draft_flag, expected_target, expected_draft in (
            (True, False, "mxf4xmxf4", "fp8xfp4"),
            (True, None, "mxf4xmxf4", "mxf4xmxf4"),
            (False, True, "fp8xfp4", "mxf4xmxf4"),
            (False, None, "fp8xfp4", "fp8xfp4"),
        ):
            with self.subTest(
                enable_w4a4_mxfp4_megamoe=target_flag,
                speculative_enable_w4a4_mxfp4_megamoe=draft_flag,
            ):
                with get_context().override_server_args(
                    model_path="dummy",
                    enable_w4a4_mxfp4_megamoe=target_flag,
                    speculative_enable_w4a4_mxfp4_megamoe=draft_flag,
                ):
                    target = self._build_fused_moe()
                    with draft_model_build_scope():
                        draft = self._build_fused_moe()

                    self.assertEqual(
                        get_exec().moe.enable_w4a4_mxfp4_megamoe, target_flag
                    )
                    self.assertEqual(
                        mega_moe._mega_moe_mma_type(target), expected_target
                    )
                    self.assertEqual(mega_moe._mega_moe_mma_type(draft), expected_draft)

    def test_draft_build_scope_restores_w4a4_on_exception(self):
        """A failed draft build must not leave the target on the draft's MMA type."""
        with get_context().override_server_args(
            model_path="dummy",
            enable_w4a4_mxfp4_megamoe=False,
            speculative_enable_w4a4_mxfp4_megamoe=True,
        ):
            with self.assertRaisesRegex(RuntimeError, "draft build failed"):
                with draft_model_build_scope():
                    self.assertTrue(get_exec().moe.enable_w4a4_mxfp4_megamoe)
                    raise RuntimeError("draft build failed")

            self.assertFalse(get_exec().moe.enable_w4a4_mxfp4_megamoe)
            target = self._build_fused_moe()
            self.assertEqual(mega_moe._mega_moe_mma_type(target), "fp8xfp4")

    def _build_fused_moe(self):
        method = UnquantizedFusedMoEMethod()
        with (
            patch.object(method, "create_weights"),
            patch.object(method, "create_moe_runner"),
            patch.object(
                fused_moe_layer_module,
                "create_moe_dispatcher",
                return_value=SimpleNamespace(),
            ),
            get_flags().moe.override(
                runner_backend=MoeRunnerBackend.AUTO,
                a2a_backend=MoeA2ABackend.MEGAMOE,
            ),
            get_parallel().override(
                moe_ep_size=1,
                moe_ep_rank=0,
                moe_tp_size=1,
                moe_tp_rank=0,
                tp_size=1,
                tp_rank=0,
            ),
        ):
            experts = fused_moe_layer_module.FusedMoE(
                num_experts=2,
                hidden_size=4,
                intermediate_size=8,
                layer_id=0,
                quant_method=method,
            )

        experts.w13_weight = torch.nn.Parameter(
            torch.zeros(0, dtype=torch.uint8), requires_grad=False
        )
        return experts

    def _get_test_buffer(self, group):
        with patch.dict(sys.modules, {"deep_gemm": self.deep_gemm}):
            return mega_moe._get_mega_moe_symm_buffer(
                group,
                num_experts=8,
                num_max_tokens_per_rank=64,
                num_topk=2,
                hidden=128,
                intermediate_hidden=256,
                mma_type="fp8xfp4",
            )


if __name__ == "__main__":
    unittest.main()
