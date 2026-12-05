# Source extraction Host regression

Run from the repository root with Python 3.10+ and CPU PyTorch installed:

```bash
python3 -m unittest discover -s python/tests/ut/torch_custom_op_litenpu -p test_source_utils.py -v
```

Two test methods cover seven real `inspect.getsource` inputs: decorator strings, multiline arguments, comments, a multiline string containing a fake function, nested functions, and plain decorator and undecorated controls. The tests load the actual leaf modules by path without importing the PyPTO native extension. The extracted functions are parsed and executed, with their original body text preserved. The actual compile snippet builder also captures a decorated inference hook and produces valid Python.

This checks Host source extraction and compile snippet generation. It does not run the emitted entry, compile a device kernel, invoke CANN or measure NPU precision/performance.
