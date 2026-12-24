# 贡献文档

欢迎参与PyPTO文档贡献，符合要求的文档将会在[PyPTO文档中心](https://pypto.gitcode.com)中呈现。

本项目支持Markdown格式的内容贡献，对应地可创建`.md`为后缀的文档或修改已存在的文档。

## 写作要求

### 通用写作规范

请参见并遵循[文档写作规范](https://gitcode.com/cann/docs/blob/master/specification/document_writing_specs.md)。

### PyPTO领域写作规范

#### 领域术语

PyPTO领域术语必须严格遵循[术语表](./zh/guide/appendix/glossary.md)中的标准表达。

#### 产品差异

产品差异内容须使用`npu`产品标签（HTML注释）包裹，标签格式以[产品标签使用规范](https://gitcode.com/cann/docs/blob/master/specification/document_writing_specs.md#%E4%BA%A7%E5%93%81%E6%A0%87%E7%AD%BE%E4%BD%BF%E7%94%A8%E8%A7%84%E8%8C%83)为准。

1. 对于接口支持度差异，可以直接写在接口文档的**产品支持情况**章节。

   <!-- npu="950" id1 -->
   - Ascend 950PR&950DT系列产品：支持
   <!-- end id1 -->
   <!-- npu="A3" id2 -->
   - Atlas A3系列产品：不支持
   <!-- end id2 -->
   <!-- npu="910b" id3 -->
   - Atlas A2系列产品：不支持
   <!-- end id3 -->

2. 对于参数的数据类型或支持度等差异，由于在表格中维护产品差异比较困难，因此建议写在接口文档的**约束说明**章节，（如[pypto.bitwise_and](./zh/api/tensor_api/operation/pypto-bitwise_and.md)）。

   - 样例1（数据类型差异）

     Tensor数据类型说明：
     <!-- npu="950" id4 -->
     - Ascend 950PR&950DT系列产品：DT_INT8，DT_UINT8，DT_INT16，DT_UINT16，DT_INT32，DT_UINT32，DT_INT64，DT_UINT64
     <!-- end id4 -->
     <!-- npu="A3" id5 -->
     - Atlas A3系列产品：DT_INT8，DT_UINT8，DT_INT16，DT_UINT16，DT_INT32，DT_UINT32
     <!-- end id5 -->
     <!-- npu="910b" id6 -->
     - Atlas A2系列产品：DT_INT8，DT_UINT8，DT_INT16，DT_UINT16，  DT_INT32，DT_UINT32
     <!-- end id6 -->

   - 样例2（参数支持度差异）

     `xxx`参数差异说明：
     <!-- npu="950" id8 -->
     - Ascend 950PR&950DT系列产品：支持该参数，取值为`1`，`2`。
     <!-- end id8 -->
     <!-- npu="A3" id10 -->
     - Atlas A3系列产品：支持该参数，取值为`2`，`3`。
     <!-- end id10 -->
     <!-- npu="910b" id11 -->
     - Atlas A2系列产品：不支持该参数。
     <!-- end id11 -->

   - 样例3（参数差异较大，需要通过表格区分或段落区分）

      <!-- npu="950" id7 -->
      Ascend 950PR&950DT系列产品支持的CastMode：

      | 源类型 | 目标类型 | 支持的CastMode |
      | ------ | -------- | -------------- |
      | DT_FP32 | DT_FP16 | RINT，ROUND，FLOOR，CEIL，TRUNC，ODD |
      | DT_FP32 | DT_HF8 | ROUND |
      | DT_FP4_E1M2 | DT_BF16 | 不支持舍入模式 |
      <!-- end id7 -->

      <!-- npu="A3" id9 -->
      Atlas A3系列产品支持的CastMode：

      | 源类型 | 目标类型 | 支持的CastMode |
      | ------ | -------- | -------------- |
      | DT_FP32 | DT_FP16 | RINT，ROUND，FLOOR，CEIL，TRUNC |
      <!-- end id9 -->

3. 对于调用示例的差异，建议通过不同的子章节区分。

     <!-- npu="950" id12 -->
   **TF32计算模式（Ascend 950PR&950DT系列产品）**

     ```python
     pypto.set_cube_tile_shapes([128, 128], [128, 128], [128, 128])
     a = pypto.tensor((16, 32), pypto.DT_FP32, "tensor_a")
     b = pypto.tensor((32, 64), pypto.DT_FP32, "tensor_b")
     extend_params = {'trans_mode': pypto.TransMode.CAST_ROUND}
     pypto.matmul(a, b, pypto.DT_FP32, extend_params=extend_params)
     ```
     <!-- end id12 -->

## 更新/新增文档

### 更新文档

如果您需要更新现有文档，可点击[PyPTO文档中心](https://pypto.gitcode.com)页面右上角的编辑按钮，跳转至源文件。修改该文件，并提交PR即可参与贡献。

### 新增文档

如果您需要新增文档，请在docs合适的目录新建Markdown，目录结构说明可参考[目录说明](./README.md#目录说明)。

1. 新建文件。

2. 编辑目录索引文件，将新建文件添加到网页。

    以API文档为例，新增接口时，先在`docs/zh/api`目录下找到[index.md](./zh/api/index.md)文件，该文件即对应API文档的组织结构。

    在对应的分类中添加新建的文件，也可新建分类后再添加。例如：

    ```{toctree}
    :maxdepth: 2

    tensor/index
    element/index
    operation/index
    datatype/index
    controlflow/index
    config/index
    symbolic/index
    newcategory/index
    ```

    在newcategory/index.md中增加以下内容：

    ```{toctree}
    :maxdepth: 2

    pypto-newapi1
    pypto-newapi1
    ```

完成上述操作后，并提交PR即可参与贡献。

## 本地构建

用户提交PR后，可以在本地使用Sphinx工具自动生成文档，详细请参考[文档构建](./README.md#文档构建)。

## 远端构建

PR合入后，将自动触发网页内容更新，最终您将在[PyPTO文档中心]( https://pypto.gitcode.com)中查看到新增内容。
