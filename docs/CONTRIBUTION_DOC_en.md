# Contribute Documentation

Welcome to contribute to the PyPTO documentation. This project supports content contribution in Markdown format. You can create documents with the `.md` extension or modify existing documents.

## Writing Requirements

### General Writing Specifications

See and follow the [Documentation Writing Specifications](https://gitcode.com/cann/docs/blob/master/specification/document_writing_specs.md).

### PyPTO Domain Writing Specifications

#### Domain Terms

PyPTO domain terms must strictly follow the standard expressions in the [Glossary](./en/guide/appendix/glossary.md).

#### Product Differences

Product difference content must be wrapped in `npu` product tags (HTML comments). For the tag format, see the [Product Tag Usage Specifications](https://gitcode.com/cann/docs/blob/master/specification/document_writing_specs.md#%E4%BA%A7%E5%93%81%E6%A0%87%E7%AD%BE%E4%BD%BF%E7%94%A8%E8%A7%84%E8%8C%83).

1. For API support differences, you can write them directly in the **Applicable Products** section of the API documentation.

   <!-- npu="950" id1 -->
   - Ascend 950PR&950DT products: Supported
   <!-- end id1 -->
   <!-- npu="A3" id2 -->
   - Atlas A3 products: Not supported
   <!-- end id2 -->
   <!-- npu="910b" id3 -->
   - Atlas A2 products: Not supported
   <!-- end id3 -->

2. It is difficult to maintain chip differences in a table. Therefore, it is recommended that you write differences such as parameter data types or support in the **Constraints** section of the API documentation (for example, [pypto.bitwise_and](./en/api/tensor_api/operation/pypto-bitwise_and.md)).

   - Sample 1 (data type differences)

     Tensor data types:
     <!-- npu="950" id4 -->
     - Ascend 950PR&950DT products: DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32, DT_UINT32, DT_INT64, DT_UINT64
     <!-- end id4 -->
     <!-- npu="A3" id5 -->
     - Atlas A3 products: DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32, DT_UINT32
     <!-- end id5 -->
     <!-- npu="910b" id6 -->
     - Atlas A2 products: DT_INT8, DT_UINT8, DT_INT16, DT_UINT16,  DT_INT32, DT_UINT32
     <!-- end id6 -->

   - Sample 2 (parameter support differences)

     `xxx` parameter differences:
     <!-- npu="950" id8 -->
     - Ascend 950PR&950DT products: This parameter is supported and can be set to `1` or `2`.
     <!-- end id8 -->
     <!-- npu="A3" id10 -->
     - Atlas A3 products: This parameter is supported and can be set to `2` or `3`.
     <!-- end id10 -->
     <!-- npu="910b" id11 -->
     - Atlas A2 products: This parameter is not supported.
     <!-- end id11 -->

   - Sample 3 (major parameter differences that require distinction by table or paragraph)

      <!-- npu="950" id7 -->
      CastMode values supported by Ascend 950PR&950DT products:

      | Source type | Target type | Supported CastMode |
      | ------ | -------- | -------------- |
      | DT_FP32 | DT_FP16 | RINT, ROUND, FLOOR, CEIL, TRUNC, and ODD |
      | DT_FP32 | DT_HF8 | ROUND |
      | DT_FP4_E1M2 | DT_BF16 | Rounding modes are not supported. |
      <!-- end id7 -->

      <!-- npu="A3" id9 -->
      CastMode values supported by Atlas A3 products:

      | Source type | Target type | Supported CastMode |
      | ------ | -------- | -------------- |
      | DT_FP32 | DT_FP16 | RINT, ROUND, FLOOR, CEIL, TRUNC |
      <!-- end id9 -->

3. For differences in calling examples, it is recommended that you distinguish them by using different subsections.

   <!-- npu="950" id12 -->
   **TF32 Computation Mode (Ascend 950PR&950DT products)**

   ```python
   pypto.set_cube_tile_shapes([128, 128], [128, 128], [128, 128])
   a = pypto.tensor((16, 32), pypto.DT_FP32, "tensor_a")
   b = pypto.tensor((32, 64), pypto.DT_FP32, "tensor_b")
   extend_params = {'trans_mode': pypto.TransMode.CAST_ROUND}
   pypto.matmul(a, b, pypto.DT_FP32, extend_params=extend_params)
   ```
   <!-- end id12 -->

## Update Documentation

If you need to update a document, find it in the docs directory. For the directory structure description, refer to [Directory Description](./README_en.md#directory-description).

Take API documentation as an example. First find the [index.md](./en/api/index.md) file in the `docs/en/api` directory. This file corresponds to the organizational structure of the API documentation.

Modify the corresponding file and submit a PR to participate in the contribution.
