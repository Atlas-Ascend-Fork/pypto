#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
""" """

import inspect

import pytest

import pypto
from pypto import pil
from pypto.config import _L1_REUSE_SIDE_BASE, _decode_cube_l1_reuse_side, _encode_cube_l1_reuse_side


def test_pass_config():
    assert pypto.get_pass_default_config(pypto.PassConfigKey.KEY_DUMP_GRAPH, True) is False
    pypto.set_pass_default_config(pypto.PassConfigKey.KEY_DUMP_GRAPH, True)
    assert pypto.get_pass_default_config(pypto.PassConfigKey.KEY_DUMP_GRAPH, False) is True

    # reset
    pypto.set_pass_default_config(pypto.PassConfigKey.KEY_DUMP_GRAPH, False)
    pypto.set_pass_default_config(pypto.PassConfigKey.KEY_DUMP_GRAPH, False)

    pypto.set_pass_config("PVC2_OOO", "ExpandFunction", pypto.PassConfigKey.KEY_DUMP_GRAPH, True)
    assert pypto.get_pass_config("PVC2_OOO", "ExpandFunction", pypto.PassConfigKey.KEY_DUMP_GRAPH, False) is True

    assert pypto.get_pass_config("PVC2_OOO", "ExpandFunction", pypto.PassConfigKey.KEY_DUMP_GRAPH, False) is True

    configs = pypto.get_pass_configs("PVC2_OOO", "ExpandFunction")
    assert configs.dumpGraph is True
    # reset
    pypto.set_pass_config("PVC2_OOO", "ExpandFunction", pypto.PassConfigKey.KEY_DUMP_GRAPH, False)

    with pytest.raises(pypto.error.PassError, match=r"Expected boolean type, but received int"):
        pypto.get_pass_default_config(pypto.PassConfigKey.KEY_DUMP_GRAPH, -2)


def test_pass_option():
    import inspect

    test_params = {
        "sg_set_scope": (5, False, False),
        "vec_nbuffer_setting": {1: 2},
        "cube_l1_reuse_setting": {-1: 6, 2: 3},
        "cube_nbuffer_setting": {-1: 2},
        "sg_set_tunevf_mode": 1,
    }
    pypto.set_pass_options(**test_params)
    option = pypto.get_pass_options()
    # 强制校验 get_pass_options 返回的 key 集合与 set_pass_options 参数集合一致，
    # 防止内部 _by_func/_by_label 等拆分字段泄漏到用户接口。
    set_params = set(inspect.signature(pypto.set_pass_options).parameters)
    assert set(option.keys()) == set_params, (
        f"get_pass_options keys {set(option.keys())} != set_pass_options params {set_params}"
    )
    for key, expect_valuie in test_params.items():
        assert option[key] == expect_valuie


class TestHashOrderConfig:
    """hashOrder 相关配置测试"""

    @staticmethod
    def test_valid_integer_keys():
        """测试合法的整数 key，存储在 *_setting 中"""
        pypto.reset_options()
        pypto.set_pass_options(vec_nbuffer_setting={-1: 4, 0: 2, 1: 3})
        option = pypto.get_pass_options()
        assert option['vec_nbuffer_setting'] == {-1: 4, 0: 2, 1: 3}

    @staticmethod
    def test_valid_func_granularity_keys():
        """测试 func{magic}_{order} 格式的 key，合并回 *_setting 中"""
        pypto.reset_options()
        pypto.set_pass_options(cube_l1_reuse_setting={"func123_0": 4, "func456_1": 2})
        option = pypto.get_pass_options()
        assert option['cube_l1_reuse_setting'] == {"func123_0": 4, "func456_1": 2}

    @staticmethod
    def test_valid_default_key():
        """测试 DEFAULT key，合并回 *_setting 中"""
        pypto.reset_options()
        pypto.set_pass_options(cube_nbuffer_setting={"DEFAULT": 4})
        option = pypto.get_pass_options()
        assert option['cube_nbuffer_setting'] == {"DEFAULT": 4}

    @staticmethod
    def test_valid_mixed_default_and_func_keys():
        """测试混合使用 DEFAULT 和 func{magic}_{order} 格式 key"""
        pypto.reset_options()
        pypto.set_pass_options(vec_nbuffer_setting={"DEFAULT": 2, "func123_0": 4})
        option = pypto.get_pass_options()
        assert option['vec_nbuffer_setting'] == {"DEFAULT": 2, "func123_0": 4}

    @staticmethod
    def test_valid_semantic_label_keys():
        """测试语义标签（非 func{magic}_{order} 格式的字符串 key），合并回 *_setting 中"""
        pypto.reset_options()
        pypto.set_pass_options(vec_nbuffer_setting={"conv": 1, "attention": 2})
        option = pypto.get_pass_options()
        assert option['vec_nbuffer_setting'] == {"conv": 1, "attention": 2}

    @staticmethod
    def test_valid_mixed_func_and_label_keys():
        """测试混合使用 func{magic}_{order} 格式和语义标签"""
        pypto.reset_options()
        pypto.set_pass_options(vec_nbuffer_setting={"func123_0": 1, "conv": 2})
        option = pypto.get_pass_options()
        assert option['vec_nbuffer_setting'] == {"func123_0": 1, "conv": 2}

    @staticmethod
    def test_valid_mixed_int_and_label_keys():
        """测试混合使用整数 key 和语义标签（合法：两者是独立概念）"""
        pypto.reset_options()
        pypto.set_pass_options(vec_nbuffer_setting={-1: 4, "conv": 2})
        option = pypto.get_pass_options()
        assert option['vec_nbuffer_setting'] == {-1: 4, "conv": 2}

    @staticmethod
    def test_invalid_mixed_int_and_func_keys():
        """测试混合使用整数 key 和 func/DEFAULT key（不合法）"""
        pypto.reset_options()
        with pytest.raises(pypto.error.FeError, match=r"cannot mix"):
            pypto.set_pass_options(vec_nbuffer_setting={-1: 4, "func123_0": 2})

    @staticmethod
    def test_valid_func_like_prefix_as_label():
        """测试以 func 开头但不匹配 func{magic}_{order} 格式的 key，视为语义标签"""
        pypto.reset_options()
        pypto.set_pass_options(cube_l1_reuse_setting={"func_0": 4})
        option = pypto.get_pass_options()
        assert option['cube_l1_reuse_setting'] == {"func_0": 4}

    @staticmethod
    def test_valid_func_without_order_as_label():
        """测试 func 前缀+数字但不含 _order 的 key，视为语义标签"""
        pypto.reset_options()
        pypto.set_pass_options(cube_nbuffer_setting={"func123": 4})
        option = pypto.get_pass_options()
        assert option['cube_nbuffer_setting'] == {"func123": 4}

    @staticmethod
    def test_invalid_semantic_label_hash_order_format():
        """测试与 hashOrder 格式冲突的 semantic label"""
        pypto.reset_options()
        with pytest.raises(pypto.error.FeError, match=r"conflicts with function-granularity hashOrder"):
            pypto.set_semantic_label("func123_0")

    @staticmethod
    def test_semantic_label_records_kernel_call_site(monkeypatch):
        """PIL 路径下记录的是 kernel 内的调用点，而不是框架内部的派发代码"""
        records = []
        monkeypatch.setattr(pypto.pypto_impl, "SetSemanticLabel", lambda *args: records.append(args))

        def kernel(src, out):
            pypto.set_vec_tile_shapes(16, 16)
            pypto.set_semantic_label("stage")
            pypto.assemble(src, [0, 0], out)

        src = pypto.tensor([16, 16], pypto.DT_FP32, "src")
        out = pypto.tensor([16, 16], pypto.DT_FP32, "out")
        pil.compile(kernel, src, out, create_new_logical_tensor=True)

        lines, first_lineno = inspect.getsourcelines(kernel)
        expected_lineno = first_lineno + next(
            i for i, line in enumerate(lines) if 'pypto.set_semantic_label("stage")' in line
        )
        assert records, "set_semantic_label should have been dispatched"
        for label, filename, lineno in records:
            assert label == "stage"
            assert filename == kernel.__code__.co_filename
            assert lineno == expected_lineno

    @staticmethod
    def test_source_location_records_kernel_call_site(monkeypatch):
        """循环里经过 helper 的 pypto.mul，SetSpan 记的是用户调用点，不是框架派发代码"""
        records = []
        monkeypatch.setattr(pypto.pypto_impl, "SetSpan", lambda *args: records.append(args))

        def scale(tile):
            value = pypto.cast(tile, pypto.DT_FP32)
            return pypto.mul(value, value)

        def kernel(src, out):
            pypto.set_vec_tile_shapes(16, 16)
            for t_idx, unroll_length in pypto.loop_unroll(
                0, 4, 1, name="t", idx_name="tIdx", unroll_list=[4, 1]
            ):
                tile = pypto.view(src, [unroll_length, 16], [t_idx * 16, 0])
                scaled = scale(tile)
                pypto.assemble(scaled, [t_idx * 16, 0], out)

        src = pypto.tensor([64, 16], pypto.DT_FP32, "src")
        out = pypto.tensor([64, 16], pypto.DT_FP32, "out")
        pil.compile(kernel, src, out, create_new_logical_tensor=True)

        scale_lines, scale_first = inspect.getsourcelines(scale)
        mul_lineno = scale_first + next(i for i, line in enumerate(scale_lines) if "pypto.mul" in line)
        kernel_lines, kernel_first = inspect.getsourcelines(kernel)
        call_lineno = kernel_first + next(i for i, line in enumerate(kernel_lines) if "scale(tile)" in line)
        loop_lineno = kernel_first + next(i for i, line in enumerate(kernel_lines) if "pypto.loop_unroll" in line)
        assert records, "SetSpan should have been called"
        assert any(filename == scale.__code__.co_filename and lineno == mul_lineno for filename, lineno in records)
        assert any(filename == kernel.__code__.co_filename and lineno == call_lineno for filename, lineno in records)
        assert any(filename == kernel.__code__.co_filename and lineno == loop_lineno for filename, lineno in records)
        for filename, lineno in records:
            assert not filename.endswith("op_registry.py")
            assert not filename.endswith("dispatcher.py")


@pytest.mark.parametrize("count", [1, _L1_REUSE_SIDE_BASE - 1])
def test_cube_l1_reuse_plain_int_range(count):
    encoded = _encode_cube_l1_reuse_side({-1: count})[-1]
    assert encoded == count
    assert _decode_cube_l1_reuse_side(encoded) == count


@pytest.mark.parametrize("count", [0, -1, _L1_REUSE_SIDE_BASE])
def test_cube_l1_reuse_plain_int_out_of_range(count):
    with pytest.raises(pypto.error.FeError, match="merge count must be an int in"):
        _encode_cube_l1_reuse_side({-1: count})
