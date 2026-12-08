"""Offline evaluation for System2 (Qwen2-VL-2B +/- the subtask LoRA).

Why this exists
---------------
The closed loop tests System2 through System1 (n=5 seeds, one sample each),
which is far too noisy and far too slow to say anything about the adapter. This
script evaluates the adapter directly on a validation jsonl: same image, same
prompt, same parse function, same fold function as production.

Three arms, one dataset, one code path:

    base       bare Qwen2-VL-2B, no adapter         -> what training started from
    lora       base + system2_subtask_lora          -> what the closed loop uses
    lora_crop  same as lora, centre-cropped image   -> tests the input-scale
                                                       hypothesis (the object
                                                       occupies ~22 px at 256)

What is actually being measured
-------------------------------
The prompt hands the model the ground-truth instruction ("Pick the egg from the
counter and place it in the cabinet."), so the object name is *given*, not
inferred from scratch. What is scored is therefore:

  1. how faithfully the model keeps the given nouns (this is the ceiling of the
     closed loop: a wrong noun is a wrong instruction for GR00T), and
  2. how reasonable the phase decomposition is (count / order vs the reference).

Reading the numbers: if `base` already keeps the nouns and `lora` does not, the
adapter is hurting. If `lora_crop` recovers nouns that `lora` loses, the limit
is input resolution, not model capacity.

Empty-output convention (2026-12-03)
------------------------------------
`fold_to_atomic_instruction` falls back to the raw instruction when the planner
returns nothing, and the raw instruction almost always equals the annotation.
That made a silent model score as perfect on `folded == annotation`. From this
version on, the fold metrics are scored only on records that produced at least
one subtask; empty outputs are counted separately in `empty_output_rate`, and
`instr_probe` is reported so the denominator is visible. Numbers produced before
this change (e.g. the 2026-12-01 run) are not comparable on `instr_exact_rate`
and `instr_obj_rate`.

Usage
-----
    # 0) inspect an unknown dataset (do this first)
    python scripts/eval/eval_system2_planner_offline.py --data <val.jsonl> --inspect

    # 1) smoke test
    python scripts/eval/eval_system2_planner_offline.py --data <val.jsonl> --limit 20 \
        --arms base,lora,lora_crop

    # 2) full run
    python scripts/eval/eval_system2_planner_offline.py --data <val.jsonl> \
        --arms base,lora,lora_crop --output /root/system2_offline_eval.json \
        --dump /root/system2_offline_records.jsonl

Schema
------
The loader auto-detects the field names (see IMAGE_KEYS / INSTR_KEYS /
SUBTASK_KEYS) so it works without knowing the export format in advance; every
key can be overridden with --image-key / --instruction-key / --subtask-key /
--annotation-key / --image-root. `--inspect` prints what it resolved and the
first few records, so a mismatch is obvious before an hour of GPU time.
"""


from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from vla.paths import system2_base, system2_lora
from vla.system2.offline_eval import ARM_HELP, OfflineEvalDataset, print_comparison, run_arm


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="validation jsonl")
    parser.add_argument("--image-root", default="", help="root for relative image paths")
    parser.add_argument("--base-model", default=system2_base())
    parser.add_argument("--lora-path", default=system2_lora())
    parser.add_argument("--arms", default="base,lora,lora_crop")
    parser.add_argument("--limit", type=int, default=0, help="evaluate only the first N records")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--crop-ratio", type=float, default=0.55)
    parser.add_argument("--upscale", type=int, default=2)
    parser.add_argument("--output", default="", help="write summary json here")
    parser.add_argument("--dump", default="", help="write per-record predictions here")
    parser.add_argument("--inspect", action="store_true",
                        help="print the detected schema and a few records, then exit")
    parser.add_argument("--image-key", default="")
    parser.add_argument("--instruction-key", default="")
    parser.add_argument("--subtask-key", default="")
    parser.add_argument("--annotation-key", default="")
    args = parser.parse_args()

    import torch

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    data_path = Path(args.data).expanduser()
    image_root = Path(args.image_root).expanduser() if args.image_root else data_path.parent
    dataset = OfflineEvalDataset(
        data_path, image_root,
        args.image_key or None, args.instruction_key or None,
        args.subtask_key or None, args.annotation_key or None,
        args.limit or None,
    )
    dataset.inspect()

    if args.inspect:
        return 0
    if not dataset.records:
        print("no usable records, aborting")
        return 2

    arms = [arm.strip() for arm in args.arms.split(",") if arm.strip()]
    unknown = [arm for arm in arms if arm not in ARM_HELP]
    if unknown:
        print(f"unknown arms: {unknown}; valid: {list(ARM_HELP)}")
        return 2

    dump_handle = open(args.dump, "a", encoding="utf-8") if args.dump else None
    summaries = []
    overall = time.time()
    try:
        for arm in arms:
            summaries.append(run_arm(
                arm, dataset, args.base_model, args.lora_path,
                args.max_new_tokens, args.crop_ratio, args.upscale, dump_handle))
    finally:
        if dump_handle is not None:
            dump_handle.close()

    print_comparison(summaries)
    print(f"\ntotal wall clock: {(time.time() - overall) / 60:.1f} min")

    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump({"data": str(data_path), "summaries": summaries}, handle,
                      ensure_ascii=False, indent=2)
        print(f"summary written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
