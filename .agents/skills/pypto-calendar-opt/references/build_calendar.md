1. The calendar is written in the format `{"schedule": {"seqNo": {"deviceId": [taskId,taskId, ...]}, ...}}`
where `deviceId` is the device number. The list of `taskId`s is the list of tasks that must be
executed on that device. `seqNo` is the sequence number.

Example of what the calendar looks like:
```json
{"schedule": {"0": {"8": [65592], "9": [65589], "10": [65591], "11": [65590], "34": [65553, 65547, 65576], "35": [65538, 65548, 65577]}}}
```

2. Every taskId has a type, AIC or AIV,
which means the task can only be launched on an AIC device or on an AIV device.
   To find out which deviceIds are AIC and which are AIV, use the scripts/get_device_info.py script.
   If the device number in the calendar is less than CUBE_CORES, its type is AIC, otherwise it is AIV.

3. Use the edges and durations from graph_data.json — a task can start only when all of its dependencies from edges are completed.

4. The main goal is to reduce the total test execution time by modifying only
./skill_opt_results/calendar_attempt_<attempt_number>.txt.
Copy ./skill_opt_results/initial_run/dump_calendar.txt as base for optimization

5. Generate a new calendar and save it in ./skill_opt_results/calendar_attempt_<attempt_number>.txt;
use ./skill_opt_results/initial_run/dump_calendar.txt as the basis.
You can swap tasks on the same device, or you can reassign a task to another device.

6. Check the newly generated calendar with agent_input.py. If something is wrong, generate a new calendar.

```bash
python scripts/agent_input.py ./skill_opt_results/initial_run/ --calendar_path ./skill_opt_results/calendar_attempt_<attempt_number>.txt --check_calendar
```

7. Run pypto code on device (check references/run_calendar.md)
