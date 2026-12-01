# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Check the actual Python receiver adapter using genuine CPU torch.where.

The diagnostic source_location decorator and native PyPTO loader are outside
this test's scope. No native SDK implementation or NPU is replaced or tested.
"""

import os
from pathlib import Path
import textwrap
from types import SimpleNamespace

import pytest

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
import torch


def _tensor_where_lines(source_text):
    """Return the Tensor.where definition, without its decorator."""
    lines = source_text.splitlines()
    matches = [index for index, line in enumerate(lines) if line.startswith("    def where(")]
    assert len(matches) == 1
    start = matches[0]
    end = start + 1
    while end < len(lines):
        stripped = lines[end].lstrip()
        if stripped and len(lines[end]) - len(stripped) <= 4:
            break
        end += 1
    return lines[start:end]


def load_actual_where_adapter():
    source = Path(__file__).resolve().parents[4] / "python/pypto/tensor.py"
    body = _tensor_where_lines(source.read_text(encoding="utf-8"))
    script = "from __future__ import annotations\n" + textwrap.dedent("\n".join(body)) + "\n"
    namespace = {"pypto": SimpleNamespace(where=torch.where)}
    exec(compile(script, str(source), "exec"), namespace)
    adapter = namespace["where"]
    assert callable(adapter)
    return adapter


@pytest.mark.parametrize("condition,receiver,other,expected", [
    ([True, False, True], [1., 2., 3.], [10., 20., 30.], [1., 20., 3.]),
    ([True, False, True], [1., 2., 3.], 0.5, [1., 0.5, 3.]),
    ([False, False], [1., 2.], [10., 20.], [10., 20.]),
    ([True, True], [1., 2.], [10., 20.], [1., 2.]),
    (True, 3., 9., 3.),
    ([[True, False, True], [False, True, False]], [[1.], [2.]], -5.,
     [[1., -5., 1.], [-5., 2., -5.]]),
])
def test_where_uses_receiver_as_true_branch(condition, receiver, other, expected):
    adapter = load_actual_where_adapter()
    condition = torch.tensor(condition, dtype=torch.bool)
    receiver = torch.tensor(receiver, dtype=torch.float32)
    other = torch.tensor(other, dtype=torch.float32) if isinstance(other, list) else other
    original = receiver.clone()
    output = adapter(receiver, condition, other)
    torch.testing.assert_close(output, torch.tensor(expected, dtype=torch.float32))
    torch.testing.assert_close(receiver, original)
