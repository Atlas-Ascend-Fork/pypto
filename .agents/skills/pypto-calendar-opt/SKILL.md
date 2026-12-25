---
name: pypto-calendar-opt
description: Use for optimizing task distribution for calendarSchedule in pypto. Requires TILE_FWK_DEVICE_ID env var set. Triggered by keywords calendar optimization, swimlane scheduling, task assignment to compute devices, calendarSchedule, static schedule.
compatibility: Requires environment variable TILE_FWK_DEVICE_ID — ID of the compute device for benchmarking. The skill will fail if this variable is not set.
---

# pypto-calendar-opt

The problem is a Flexible job shop scheduling problem.
You have several vector and cube devices; the lists of cube devices and vector devices are provided.
Each task has a type (vector or cube) and also has dependencies.


## Step 1. Preparation

1. Save original file with code to a temporary location — you will need it for restoration.
2. Before the function call that runs the test, insert the following lines:
   ```python
   pypto.set_debug_options(runtime_debug_mode=1)
   pypto.set_options(runtime_options={"calendar_dump": True})
   ```
3. Create the folder ./skill_opt_results/initial_run/

4. Run the test. Save the ./output folder to ./skill_opt_results/initial_run/output

5. Determine the device number from the environment variable TILE_FWK_DEVICE_ID (e.g.: `echo $TILE_FWK_DEVICE_ID`).
   If the variable is not set — stop and ask the user to set it.
   Use this same number in all runs (including the `-d` flag) and in the checks — this way the run device
   and the validator device (`agent_input.py` takes it from the same TILE_FWK_DEVICE_ID) always match.

6. Collect the first-run task data with `agent_input.py`: run the script with the first-run output folder as the argument and save its output to `./skill_opt_results/graph_data.json`.

```bash
python scripts/agent_input.py ./skill_opt_results/initial_run/output  > ./skill_opt_results/graph_data.json
```

7. Description of the graph_data.json data format. Task durations are measured in us (microseconds).
   Edges in the graph represent task dependencies. For example, the edge `[65537,65585]`
   means that task 65585 depends on task 65537.

   ```json
   {
      "durations": {
         "seqNo": {
            "taskId": {
               "duration": 10.04,
               "type": "AIC"
            },
            "taskId": {
               "duration": 5.76,
               "type": "AIV"
            }
         }
      },
      "edges": [
          [65537, 65585],
          [65538, 65549],
          [65538, 65550]
      ]
    }
    ```

## Step 2. Calendar optimization

Check references/build_calendar.md to understand how to propose a new calendar.
Check references/run_calendar.md to understand how to run a new calendar.

Make exactly 5 attempts — do not stop early, even if an attempt brings no improvement.
Every attempt consists of the following steps:

1) Generate new calendar and save it in ./skill_opt_results/calendar_attempt_<attempt_number>.txt
2) Run the user's pypto code with the calendar
3) Get the e2e time of the test execution
4) Use the result and files in output to improve the next attempt.


## Step 3. Show Results
Display the results to the user in the following format:

| testcase | baseline (us) | optimized (us) | baseline_output | optimized_output |
| ----------- | ----------- | ----------- |----------- |----------- |
| path to .py file with pypto code | e2e time of the first run. Print only the number (us) | e2e time of the best attempt. Print only the number (us) | path to output files of the baseline | path to output files of the best attempt |
