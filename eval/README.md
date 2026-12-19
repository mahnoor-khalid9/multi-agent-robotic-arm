# eval/: missions, test sets and scorers (evaluation only)

Scorers use the simulator's true poses, which the agents never read (runs need `--truth`).

| File | Content |
|---|---|
| `rlbench_<task>_medium_s42.json` | one-request mission files for the RLBench-adapted scenes (`run.py --instructions`) |
| `snack_kitchen.json`, `snack_kitchen_trays_first.json`, `best_effort.json` | test sets for the kitchen scene |
| `run.sh` | runs a test set in a fresh headless simulator and scores it -> `out/eval/<date>/<set>_<time>/` |
| `report.py` | labels each request success / false success / refused / partial |
| `study.py`, `study_tasks.py`, `study_tasks.json` | the ECE 620 reliability study runner and its 13 tasks |
| `ft_labels.py` | fault-tree events of one trial, from the run's records and true poses |
| `physical_check.py` | contacts and release of one request, from the simulator's contact log |
| `snack_kitchen_easy_s42.json` | the reference scene record (regions, object sizes) the scorers read |
