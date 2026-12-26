# Graph Capturing Mode Operator Development Sample

This sample demonstrates how to enable graph capturing mode and execute a captured graph, based on a custom Softmax operator.

## Overview

As performance optimization deepens, the host-side overhead introduced by eager mode becomes a bottleneck. This directory currently focuses on:
- **ACLGraph**: Using graph capturing mode (ACLGraph) to offload related tasks to the device for execution, reducing host-side overhead. When the captured graph needs to execute multiple times, you do not need to resubmit tasks. You only need to call the `replay` interface multiple times.

## Sample Features

- **Decorator Annotation**: PyPTO custom operators that interface with `torch.compile` require the `@allow_in_graph` decorator to avoid graph segmentation errors.
- **FakeTensor Handling**: PyPTO custom operators that interface with `torch.compile` must check whether the input is a `FakeTensor`. If it is, return an empty tensor directly.
- **Model Compilation**: Call `torch.compile` to compile the model.
- **Graph Capture**: Use `with torch.npu.graph(g):` to capture the tasks of the first execution of the model.
- **Execute Captured Graph**: Call `replay` to execute the captured graph and compute the Softmax result.

## PyPTO Pro Version

- **`aclgraph_pro.py`**: Pro ACLGraph sample demonstrating:
  - eager warmup and JIT compilation of a Pro softmax kernel;
  - direct capture of the Pro kernel with `torch.npu.NPUGraph`;
  - capture followed by replay, including repeated replays after updating the input buffer in place;
  - precision comparison against `torch.softmax`.

Key differences from the Tensor version:

- Pro kernel launches can be captured directly by `torch.npu.NPUGraph`; `torch.compile`, `@allow_in_graph`, and `FakeTensor` handling are not required.
- Run an eager warmup before capture so JIT compilation does not happen inside the capture region.
- Graph capture records concrete input/output addresses and shapes. Update input data with in-place `copy_`; changing the shape or tensor address requires re-capturing the graph.
- Pro samples target Ascend 950; on other devices or environments without `pypto_pro`, they print `SKIP` and exit successfully.

## Code Structure

- **`aclgraph/`**:
  - `aclgraph.py`: Tensor graph-capture sample, including graph-capture setup, captured-graph execution, and precision comparison against native PyTorch operators.
  - `aclgraph_pro.py`: Pro graph-capture sample that captures a Pro softmax kernel and replays it multiple times.

## Running the Sample

### Environment Setup

```bash
# Configure the CANN environment variables
# After installation, configure the environment variables. For the actual path of set_env.sh, refer to the following command.
# The environment variable configuration above takes effect only in the current window. You can write the commands into an environment variable configuration file (for example, .bashrc) as needed.

# Default path installation, using the root user as an example (for non-root users, replace /usr/local with ${HOME})
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# Set the device ID
export TILE_FWK_DEVICE_ID=0
```

### Execute the Script

```bash
python3 examples/03_advanced/aclgraph/aclgraph.py
```

Run the Pro sample:

```bash
python3 examples/03_advanced/aclgraph/aclgraph_pro.py
python3 examples/03_advanced/aclgraph/aclgraph_pro.py --list
```

## Precautions
- When the captured graph needs to execute multiple times, update the corresponding input data.
- During graph capture, calling memory synchronization functions is illegal and causes capture failure.
