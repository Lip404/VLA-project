# Data pipeline

Run every script from the repository root. They resolve `exported_frames/`
relative to the current working directory, not relative to the file.

## Order

1. `export_frames.py` - robocasa lerobot dataset -> `exported_frames/episode_*/`
2. `gen_subtasks.py` - Qwen2-VL-2B over the exported frames ->
   `exported_frames/train_episode_with_subtask_list.jsonl`
3. `build_index.py` - episode dirs + `anno.json` -> `exported_frames/train.jsonl`
4. `split_train_val.py` -> `dataset_subtask_train.jsonl` /
   `dataset_subtask_val.jsonl` (seed 42, 10 percent validation)
5. `check_jsonl.py` - spot-check the first record and its first image

## Caveats

- `export_frames.py` and `split_train_val.py` hardcode
  `/Users/qianliaopeng/VLA_local/VLA-project`. Change them before running on
  another machine.
- `export_frames.py` and `gen_subtasks.py` default to CPU. Move to CUDA before
  any real run.
- This pipeline produced the v1 subtask labels. For the v2 retrain the labels
  should come from robocasa's own `language_instruction`, not from a VLM: using
  the model to write its own training targets imports its hallucinations
  (observed: `egg` reported as `apple`).
