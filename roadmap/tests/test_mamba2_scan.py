"""Kiểm tra chọn kernel khi không có H100 ở local."""
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from roadmap.common.recurrent import _scan


@pytest.mark.parametrize("hopper,ge_34,ge_371,fused", [
    (True, True, False, True),    # H100 + Triton 3.5.1
    (True, True, True, False),    # H100 + Triton >= 3.7.1
    (True, False, False, False),
    (False, True, False, False),  # A100
])
def test_ssd_dispatch(monkeypatch, hopper, ge_34, ge_371, fused):
    ops = SimpleNamespace(chunk_simple_gla=Mock(return_value=("chunk", None)),
                          fused_chunk_simple_gla=Mock(return_value=("fused", None)))
    flags = SimpleNamespace(IS_NVIDIA_HOPPER=hopper, TRITON_ABOVE_3_4_0=ge_34, TRITON_ABOVE_3_7_1=ge_371)
    monkeypatch.setitem(sys.modules, "fla.ops.simple_gla", ops)
    monkeypatch.setitem(sys.modules, "fla.utils", flags)
    q = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16)
    k, v, g = object(), object(), object()
    assert _scan(q, k, v, g=g) == ("fused" if fused else "chunk")
    chosen, other = ops.fused_chunk_simple_gla, ops.chunk_simple_gla
    if not fused:
        chosen, other = other, chosen
    chosen.assert_called_once_with(q, k, v, g=g, scale=1.0)
    other.assert_not_called()
