# Data pipeline

Five numbered scripts in `scripts/data/`, run in this order from the repository
root. Each one reads what the previous one wrote; `exported_frames/` is
git-ignored.

| Step | Script | Reads | Writes |
|---|---|---|---|
| 1 | `01_export_episode_frames.py` | robocasa lerobot dataset (`--lerobot-root`) | `exported_frames/episode_*/` (frames + `anno.json`) |
| 2 | `02_build_episode_index.py` | the episode directories | `exported_frames/train.jsonl` |
| 3 | `03_annotate_episode_subtasks.py` | `train.jsonl` | `train_episode_with_subtask_list.jsonl` (adds `subtask_list`) |
| 4 | `04_split_train_val.py` | the file from step 3 | `dataset_subtask_train.jsonl`, `dataset_subtask_val.jsonl` (seed 42, 10 percent of the episodes for validation, both views of an episode on the same side) |
| 5 | `05_inspect_dataset_sample.py` | any jsonl | prints the first record and opens its first image |

Every script has `--help`. Paths are relative to the current directory, so run
them from the repository root.

## Notes

- Step 3 defaults to `--device cpu`. Use `--device cuda` on a GPU; on Apple
  Silicon keep `cpu` because MPS crashes on multi-frame Qwen2-VL inference.
- This pipeline produced the v1 subtask labels. For the v2 retrain the labels
  should come from robocasa's own `language_instruction`, not from a VLM: using
  the model to write its own training targets imports its hallucinations
  (observed: `egg` reported as `apple`).
- The v1 split shuffled rows, so the two camera views of one episode could land
  on both sides: 33 of the 50 v1 validation episodes had their other view in
  training. The script now splits by episode; v1 validation numbers are
  optimistic.
- Training then runs `scripts/train/train_system2_planner_lora.py`, which uses
  the same prompt as inference (`vla/system2/prompts.py`).

## Record fields

`train.jsonl` (step 2):

| Field | Description |
| --- | --- |
| episode_id | Unique identifier for a robot episode |
| image_paths | Ordered list of frame paths |
| language_instruction | High-level natural language task instruction |
| anno_path | Path to the original simulation annotation json |

Step 3 adds one field:

| New field | Description |
| --- | --- |
| subtask_list | VLM-generated ordered subtask sequence, `List[str]` |
