# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Unit tests for Batch 2 standalone NPU/CUDA throughput optimization switches."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from verl_speco.models.dflash import modeling_dflash
from verl_speco.models.dflash.modeling_dflash import DFlashRMSNorm
from verl_speco.models.dsv4_dspark.backbone import norm as dsv4_norm


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_rmsnorm_matches_eager_for_dflash_and_dsv4(dtype):
    torch.manual_seed(19)
    for norm_cls in (DFlashRMSNorm, dsv4_norm.RMSNorm):
        norm = norm_cls(16, eps=1e-6).to(dtype=dtype)
        with torch.no_grad():
            norm.weight.uniform_(0.5, 1.5)
        x_ref = torch.randn(2, 5, 16, dtype=dtype, requires_grad=True)
        x_opt = x_ref.detach().clone().requires_grad_(True)

        norm.use_fused_rmsnorm = False
        y_ref = norm(x_ref)
        y_ref.float().sum().backward()
        w_grad_ref = norm.weight.grad.clone()

        norm.zero_grad(set_to_none=True)
        norm.use_fused_rmsnorm = True
        y_opt = norm(x_opt)
        y_opt.float().sum().backward()

        tol = 2e-2 if dtype == torch.bfloat16 else 1e-5
        torch.testing.assert_close(y_opt, y_ref, atol=tol, rtol=tol)
        torch.testing.assert_close(x_opt.grad, x_ref.grad, atol=tol, rtol=tol)
        torch.testing.assert_close(norm.weight.grad, w_grad_ref, atol=tol, rtol=tol)


def test_fused_rmsnorm_dispatches_npu_kernel_when_on_npu(monkeypatch):
    norm = DFlashRMSNorm(8, eps=1e-6)
    norm.use_fused_rmsnorm = True
    calls = []

    def fake_npu_rms_norm(x, weight, *, epsilon):
        calls.append((x.shape, weight.dtype, epsilon))
        return (x * weight, None)

    class _FakeNpuTensor(torch.Tensor):
        @property
        def device(self):  # type: ignore[override]
            return SimpleNamespace(type="npu")

    monkeypatch.setattr(modeling_dflash, "_get_npu_rms_norm", lambda: fake_npu_rms_norm)
    x = torch.ones(2, 3, 8).as_subclass(_FakeNpuTensor)
    out = norm(x)
    assert len(calls) == 1
    assert calls[0] == ((2, 3, 8), torch.float32, 1e-6)
    assert out.shape == (2, 3, 8)
