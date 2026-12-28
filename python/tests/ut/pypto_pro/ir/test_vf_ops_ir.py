# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Vector IR of the VF API workload."""

from pathlib import Path

from pypto_pro import ir
from pypto_pro.runtime.kernel import parse_target_program
from st.pypto_pro.frontend.vf_api import test_vf_ops
from test_common import assert_ir_matches_dump


def test_vf_ops_ir_dump():
    parsed = parse_target_program(test_vf_ops.test_vf_ops_kernel, ir.SectionKind.Vector)
    assert parsed.matched
    assert_ir_matches_dump(parsed.program, Path(__file__).with_suffix("") / "test_vf_ops_ir_dump.pypto")
