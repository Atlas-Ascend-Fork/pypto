# 源码提取 Host 回归

在仓库根目录执行，需要 Python 3.10+ 和 CPU PyTorch：

```bash
python3 -m unittest discover -s python/tests/ut/torch_custom_op_litenpu -p test_source_utils.py -v
```

两个测试方法覆盖七种真实 `inspect.getsource` 输入：装饰器字符串、多行参数、注释、含伪函数的多行字符串、嵌套函数，以及普通装饰器和未装饰函数。通过路径加载原始 leaf 模块以避免原生扩展依赖。测试解析并执行提取结果，核对源码正文原样保留。实际编译片段生成器也会捕获带装饰器的推导函数，并生成合法的 Python 代码。

验证范围是 Host 源码提取和片段生成。测试没有调用生成的编译入口、编译设备内核、调用 CANN SDK 或测量 NPU 精度及性能。
