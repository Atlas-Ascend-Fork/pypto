# PyPTO Pro 测试反模式与整改正反例

审计测试代码时，重点识别下列看似「测试已通过」、实则无法真正拦截回归的典型反模式。

## 1. 用子串匹配替代完整 Golden（`PTA-004`）

- **反模式**：
  ```python
  assert "TADD(" in cce_code
  ```
  问题：即使周围多插了冗余同步、参数顺序错位或漏掉有效区设置，子串依然匹配。
- **规范写法**：使用完整 golden 文件（IR 用 `.pypto`，CCE 设备代码用 `.pypto.cce`，Host 启动代码用 `.pypto.cpp`）做全文比对，必要时再叠加结构化 IR 节点断言。

## 2. 盲目使用 `equal_nan=True` 洗白意外 NaN（`PTA-005`）

- **反模式**：
  ```python
  torch.testing.assert_close(out.cpu(), ref, rtol=1e-3, atol=1e-3, equal_nan=True)
  ```
  问题：当正常有限输入因溢出意外产生 NaN 且参考实现同步出错时，`equal_nan=True` 直接判通过。
- **规范写法**：先独立断言 NaN/Inf 位置与契约一致（纯有限输入断言 `not torch.isnan(out).any()`），再仅对 `finite = torch.isfinite(ref)` 子集做容差比对。

## 3. 负向测试捕获宽泛异常且不查消息（`PTA-002` / `PTA-012`）

- **反模式**：
  ```python
  with pytest.raises(Exception):
      bad_kernel(...)
  ```
  问题：就算因拼写错误抛了 `AttributeError` 或因内部崩溃抛了 `CodegenInner`，用例照样通过，根本没证明是目标参数校验生效。
- **规范写法**：锁定具体 `_errors.py` 错误子类并校验关键消息：
  ```python
  with pytest.raises(InvalidVal, match="multiple of 16, got 24"):
      bad_kernel(...)
  ```

## 4. 只有拒绝用例、没有紧邻合法对照（`PTA-003`）

- **反模式**：只写了一条 `test_reject_bad_scope` 断言报错，同文件没有对应的合法调用测试。
- **规范写法**：每条作用域/参数拒绝用例旁边紧邻放一条合法邻居对照（例如 `section_cube` 拒绝 VF 旁边放 `section_vector` 正常调 VF），证明是精准拒绝而不是把整条路径写崩了。

## 5. 全 0 / 全 1 / 无 seed 随机输入隐藏地址与精度 Bug（`PTA-005`）

- **反模式**：输入 `torch.ones(16, 37)` 或未设 seed 的 `torch.randn(...)`，且输出直接用 `torch.empty(...)` 不填哨兵。
- **规范写法**：
  - 搬运/尾块/布局测试使用唯一坐标编码 `inp[r, c] = r * 1000 + c + 1`，并在输出周边预填独特哨兵值（如 `-9999.0`），计算后验证保护区原封不动。
  - 随机输入必须固定 seed（`torch.manual_seed(0)` / `np.random.default_rng(0)`），精度专项优先构造定向值（`±0.0`、双侧 `NaN/±Inf`、`±0.5/±1.5`、极值与大数吃小数序列）。

## 6. 伪 ST（只导包未上板 / 缺少同步或断言，`PTA-006`）

- **反模式**：放在 `tests/st/pypto_pro/` 下的用例只调用了编译、或者 `import torch_npu` 后仅执行 kernel 却漏了 `torch.npu.synchronize()` 与参考比对。
- **规范写法**：ST 必须同时满足五件事——输入在目标 NPU 设备、被测 kernel 真机执行、显式 `synchronize()`、未关掉结果比对、对照独立权威参考；并按执行时长区分**前冒烟**（关键场景）与**后冒烟**（corner case）。

## 7. 压制失败（无理由 `skip` / `xfail` / 放宽阈值，`PTA-007`）

- **反模式**：新改动引入失败后随手加 `@pytest.mark.skip`、`xfail`、注释掉 `assert_close` 或把 `atol` 从 `1e-4` 放宽到 `0.5` 硬洗成绿灯。
- **规范写法**：硬件/arch 不支持时使用带明确理由的 `@pytest.mark.soc(...)` 或 `skipif`；误差阈值必须绑定算子数学契约、dtype 精度与累加规模并在注释中说明依据。
