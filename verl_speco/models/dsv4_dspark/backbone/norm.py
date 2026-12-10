# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License");
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""* :class:`RMSNorm` -- learnable per-channel scale, ones-init."""

from __future__ import annotations

import importlib

import torch
import torch.nn.functional as F
from torch import nn

_NPU_RMS_NORM_CHECKED = False
_NPU_RMS_NORM_FN = None


def _get_npu_rms_norm():
    global _NPU_RMS_NORM_CHECKED, _NPU_RMS_NORM_FN
    if not _NPU_RMS_NORM_CHECKED:
        try:
            torch_npu = importlib.import_module("torch_npu")
            _NPU_RMS_NORM_FN = getattr(torch_npu, "npu_rms_norm", None)
        except Exception:  # noqa: BLE001
            _NPU_RMS_NORM_FN = None
        _NPU_RMS_NORM_CHECKED = True
    return _NPU_RMS_NORM_FN


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps
        self.use_fused_rmsnorm = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_fused_rmsnorm:
            weight = (
                self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
            )
            if x.device.type == "npu":
                npu_rms_norm = _get_npu_rms_norm()
                if npu_rms_norm is not None:
                    return npu_rms_norm(x, weight, epsilon=self.eps)[0]
            if hasattr(F, "rms_norm"):
                return F.rms_norm(x, (x.shape[-1],), weight, self.eps)
        in_dtype = x.dtype
        x32 = x.to(torch.float32)
        x_normed = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x_normed.to(in_dtype)

    def extra_repr(self) -> str:
        return f"{tuple(self.weight.shape)}, eps={self.eps}"


class UnweightedRMSNorm(nn.Module):
    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps).to(
            x.dtype
        )

    def extra_repr(self) -> str:
        return f"eps={self.eps}"
