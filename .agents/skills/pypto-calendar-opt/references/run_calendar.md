Before running the pypto test with the calendar located inside
./skill_opt_results/calendar_attempt_<attempt_number>.txt,
you need to do the following things:

1. Insert this code snippet inside the pypto code. Paste it before the code block of
   the kernel implementation.

```python
with open("./skill_opt_results/calendar_attempt_<attempt_number>.txt", "r") as f:
   calendar = f.read()
   pypto.set_debug_options(runtime_debug_mode=1)
   pypto.set_options(runtime_options={
      "calendar_schedule": calendar,
      "calendar_dump": True
   })
```

2. Set the environment variable ENABLE_AICORE_RESOLVE to true.
   This env variable should be active only when you run the test with the calendar.

```bash
export ENABLE_AICORE_RESOLVE=true
```

3. Run test, copy output folder ./skill_opt_results/attempt_N/output
4. After the test execution, in the output folder you can find merged_swimlane.json.
   Parse the e2e time via scripts/get_e2e_time.py. It is the execution time of the test.

```bash
python scripts/get_e2e_time.py <output>/merged_swimlane.json
```

5. After that restore original code. Unset ENABLE_AICORE_RESOLVE env variable.
   It needs to do at every attempt.
