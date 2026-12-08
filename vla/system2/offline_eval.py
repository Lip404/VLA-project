"""Offline evaluation of the System-2 planner: data loading, arms and metrics.

`scripts/eval/eval_system2_planner_offline.py` is the command line on top of this
module. Everything that needs torch or the planner imports it lazily inside
`run_arm`, so the schema detection and the metric helpers import (and are unit
tested) without a GPU stack.
"""

from __future__ import annotations

import gc
import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from PIL import Image

from vla.paths import REPO_ROOT
from vla.system2.instruction_folding import fold_to_atomic_instruction
from vla.system2.subtask_parsing import parse_subtasks_field

IMAGE_KEYS = ["image", "image_path", "img", "img_path", "frame", "frame_path",
              "rgb", "path", "image_file"]
INSTR_KEYS = ["instruction", "task", "task_description", "annotation",
              "canonical_task", "canonical_instruction", "question"]
SUBTASK_KEYS = ["subtasks", "subtask_list", "target", "answer", "label",
                "response", "output", "gt_subtasks", "reference"]
ANNOT_KEYS = ["atomic_instruction", "canonical_instruction", "annotation",
              "task_description", "canonical_task"]

# noun extraction, mirroring what fold_to_atomic_instruction looks for but
# slightly more forgiving so paraphrases still score
OBJ_PATTERNS = [
    re.compile(r"pick(?:s|ed)? up (?:the )?([a-z][a-z ]*)"),
    re.compile(r"pick(?:s|ed)? (?:up )?(?:the )?([a-z][a-z ]*)"),
]
DEST_PATTERNS = [
    re.compile(r"(?:place(?:s|d)?|put(?:s)?) (?:the )?[a-z][a-z ]* in(?:to)? (?:the )?([a-z][a-z ]*)"),
    re.compile(r"(?:move(?:s|d)?|bring(?:s)?) (?:the )?[a-z][a-z ]* (?:in)?to (?:the )?([a-z][a-z ]*)"),
]
FILLER = {"the", "a", "an", "it", "its", "and", "then", "up", "in", "into",
          "from", "to", "towards", "toward", "of", "on", "robot", "arm", "gripper"}


# --------------------------------------------------------------------------- #
# data loading
# --------------------------------------------------------------------------- #
def pick(record: Dict[str, Any], keys: Iterable[str], override: Optional[str]) -> Optional[str]:
    """First key present with a non-empty value (str or list, e.g. subtasks)."""
    if override:
        return override if override in record else None
    for key in keys:
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return key
        if isinstance(value, list) and value:
            return key
    return None


def message_instruction(record: Dict[str, Any]) -> Optional[str]:
    """Fall back to the last user turn of a chat-style record."""
    messages = record.get("messages")
    if not isinstance(messages, list):
        return None
    for msg in reversed(messages):
        if not isinstance(msg, dict) or msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    return part.get("text")
    return None


def resolve_image(path_value: Any, image_root: Path) -> Optional[Path]:
    """Resolve an image path; relative paths are tried against image_root only.

    Never resolves against the process CWD: on the card the CWD is the repo
    root, and picking up an unintended same-named file there would silently
    score the wrong image.
    """
    if isinstance(path_value, list):
        path_value = path_value[0] if path_value else None
    if not isinstance(path_value, str) or not path_value.strip():
        return None
    path = Path(path_value).expanduser()
    if path.is_absolute():
        return path if _exists(path) else None
    for base in (image_root, REPO_ROOT):
        candidate = base / path
        if _exists(candidate):
            return candidate
    return None


def _exists(path: Path) -> bool:
    """`Path.exists()` but tolerant of unreadable parents."""
    try:
        return path.exists()
    except (PermissionError, OSError):
        return False


def normalise(text: str) -> str:
    text = " ".join(str(text).lower().replace("_", " ").split())
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    text = " ".join(text.split())
    text = re.sub(r"\bthe\b", " ", text)
    return " ".join(text.split())


def first_match(patterns: List[re.Pattern], sentences: Iterable[str]) -> Optional[str]:
    for sentence in sentences:
        low = " ".join(str(sentence).lower().split())
        for pattern in patterns:
            match = pattern.search(low)
            if match:
                return match.group(1).strip()
    return None


def extract_obj(sentences: Iterable[str]) -> Optional[str]:
    return first_match(OBJ_PATTERNS, sentences)


def extract_dest(sentences: Iterable[str]) -> Optional[str]:
    return first_match(DEST_PATTERNS, sentences)


# --------------------------------------------------------------------------- #
# dataset
# --------------------------------------------------------------------------- #
class OfflineEvalDataset:
    def __init__(self, path: Path, image_root: Path, image_key: Optional[str],
                 instruction_key: Optional[str], subtask_key: Optional[str],
                 annotation_key: Optional[str], limit: Optional[int]) -> None:
        self.path = path
        self.image_root = image_root
        self.records: List[Dict[str, Any]] = []
        self.missing_images = 0
        self.skipped = 0

        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    self.skipped += 1
                    continue
                self.records.append(self._materialise(
                    record, image_key, instruction_key, subtask_key, annotation_key))
                if limit and len(self.records) >= limit:
                    break

        self.missing_images = sum(1 for r in self.records if r["image_path"] is None)

    def _materialise(self, record: Dict[str, Any], image_key: Optional[str],
                     instruction_key: Optional[str], subtask_key: Optional[str],
                     annotation_key: Optional[str]) -> Dict[str, Any]:
        image_field = pick(record, IMAGE_KEYS, image_key) if not image_key \
            else (image_key if image_key in record else None)
        instruction_field = pick(record, INSTR_KEYS, instruction_key) if not instruction_key \
            else (instruction_key if instruction_key in record else None)
        subtask_field = pick(record, SUBTASK_KEYS, subtask_key) if not subtask_key \
            else (subtask_key if subtask_key in record else None)
        annotation_field = pick(record, ANNOT_KEYS, annotation_key) if not annotation_key \
            else (annotation_key if annotation_key in record else None)

        image_path = resolve_image(record.get(image_field), self.image_root) if image_field else None
        instruction = record.get(instruction_field) if instruction_field else None
        if instruction is None:
            instruction = message_instruction(record)

        subtasks = parse_subtasks_field(record.get(subtask_field)) if subtask_field else []
        instruction = str(instruction).strip() if instruction else None

        annotation = None
        if annotation_field and isinstance(record.get(annotation_field), str):
            candidate = record[annotation_field]
            # skip values that are obviously not an atomic instruction
            if "_" not in candidate or " " in candidate:
                annotation = candidate.strip()
        if annotation is None and instruction and instruction.lower().startswith("pick"):
            annotation = instruction

        return {
            "raw": record,
            "image_path": image_path,
            "instruction": instruction,
            "gt_subtasks": subtasks,
            "annotation": annotation,
            "fields": {
                "image": image_field,
                "instruction": instruction_field,
                "subtasks": subtask_field,
                "annotation": annotation_field,
            },
        }

    def inspect(self, count: int = 3) -> None:
        print(f"data file : {self.path}")
        print(f"records   : {len(self.records)}"
              f"   (unparsable lines skipped: {self.skipped})")
        if not self.records:
            return
        fields = self.records[0]["fields"]
        print(f"resolved  : image={fields['image']} instruction={fields['instruction']} "
              f"subtasks={fields['subtasks']} annotation={fields['annotation']}")
        print(f"no image  : {self.missing_images}/{len(self.records)} records")
        for idx, record in enumerate(self.records[:count]):
            print(f"\n--- record {idx} ---")
            print("  keys      :", sorted(record["raw"].keys()))
            print("  image     :", record["image_path"])
            print("  instruction:", (record["instruction"] or "")[:120])
            print("  gt_subtasks:", record["gt_subtasks"][:4])
            print("  annotation :", (record["annotation"] or "")[:120])


# --------------------------------------------------------------------------- #
# arms
# --------------------------------------------------------------------------- #
def crop_upscale(image: Image.Image, ratio: float, upscale: int) -> Image.Image:
    width, height = image.size
    side_w, side_h = int(width * ratio), int(height * ratio)
    left = max(0, (width - side_w) // 2)
    top = max(0, (height - side_h) // 2)
    crop = image.crop((left, top, left + side_w, top + side_h))
    if upscale > 1:
        crop = crop.resize((side_w * upscale, side_h * upscale), Image.Resampling.LANCZOS)
    return crop


ARM_HELP = {
    "base": "base Qwen2-VL-2B, no adapter",
    "lora": "base + system2_subtask_lora",
    "lora_crop": "lora, image centre-cropped and upscaled",
}


def run_arm(arm: str, dataset: OfflineEvalDataset, base_model: str, lora_path: str,
            max_new_tokens: int, crop_ratio: float, upscale: int,
            dump: Optional[Any]) -> Dict[str, Any]:
    import torch
    from vla.system2.qwen2vl_lora_planner import System2Qwen2VLPlanner

    use_lora = arm in ("lora", "lora_crop")
    use_crop = arm == "lora_crop"
    print(f"\n=== arm {arm} ({ARM_HELP[arm]}) ===")

    load_start = time.time()
    planner = System2Qwen2VLPlanner(
        base_model=base_model,
        lora_path=lora_path if use_lora else None,
    )
    print(f"model loaded in {time.time() - load_start:.1f}s "
          f"(adapter tensors: {planner.copied})")

    counters: Counter = Counter()
    confusion: Counter = Counter()
    confusion_dest: Counter = Counter()
    latencies: List[float] = []
    parse_failures: List[int] = []
    noun_failures: List[Dict[str, Any]] = []
    total = len(dataset.records)
    arm_start = time.time()

    for idx, record in enumerate(dataset.records):
        if record["image_path"] is None:
            counters["missing_image"] += 1
            continue
        try:
            image = Image.open(record["image_path"]).convert("RGB")
        except Exception as error:  # pragma: no cover - corrupt file
            counters["image_error"] += 1
            print(f"  [skip] {record['image_path']}: {error}")
            continue
        if use_crop:
            image = crop_upscale(image, crop_ratio, upscale)

        instruction = record["instruction"] or ""
        started = time.time()
        raw, subtasks = planner.plan(image, instruction, max_new_tokens=max_new_tokens)
        latency = time.time() - started
        latencies.append(latency)
        counters["n"] += 1

        if not subtasks:
            counters["parse_fail"] += 1
            parse_failures.append(idx)

        gt = record["gt_subtasks"]
        pred_norm = [normalise(item) for item in subtasks]
        gt_norm = [normalise(item) for item in gt]

        counters["count_match"] += int(len(subtasks) == len(gt)) if gt else 0
        counters["count_probe"] += int(bool(gt))
        counters["order_match"] += int(pred_norm == gt_norm) if gt else 0
        counters["order_probe"] += int(bool(gt))

        pred_obj = extract_obj(subtasks)
        pred_dest = extract_dest(subtasks)
        gt_obj = extract_obj(gt) if gt else None
        gt_dest = extract_dest(gt) if gt else None

        if gt_obj:
            counters["obj_probe"] += 1
            hit = int(pred_obj == gt_obj)
            counters["obj_match"] += hit
            if not hit:
                confusion[(gt_obj, pred_obj or "<none>")] += 1
                noun_failures.append({
                    "index": idx,
                    "image": str(record["image_path"]),
                    "gt_obj": gt_obj,
                    "pred_obj": pred_obj,
                    "pred_subtasks": subtasks,
                })
        if gt_dest:
            counters["dest_probe"] += 1
            counters["dest_match"] += int(pred_dest == gt_dest)
            if pred_dest != gt_dest:
                confusion_dest[(gt_dest, pred_dest or "<none>")] += 1

        folded = fold_to_atomic_instruction(subtasks, fallback=instruction)
        annotation = record["annotation"]
        empty_output = not subtasks
        if empty_output:
            counters["empty_output"] += 1
        if annotation and not empty_output:
            counters["instr_probe"] += 1
            same = normalise(folded) == normalise(annotation)
            counters["instr_exact"] += int(same)
            counters["instr_obj_ok"] += int(extract_obj([folded]) == extract_obj([annotation]))

        if dump is not None:
            dump.write(json.dumps({
                "arm": arm,
                "index": idx,
                "image": str(record["image_path"]),
                "instruction": instruction,
                "raw": raw,
                "subtasks": subtasks,
                "folded": folded,
                "annotation": annotation,
                "gt_subtasks": gt,
                "pred_obj": pred_obj,
                "gt_obj": gt_obj,
                "empty_output": empty_output,
            }, ensure_ascii=False) + "\n")
            dump.flush()

        if (idx + 1) % 25 == 0 or idx + 1 == total:
            elapsed = time.time() - arm_start
            rate = elapsed / max(1, counters["n"])
            remaining = (total - idx - 1) * rate
            print(f"  [{arm}] {idx + 1}/{total}  "
                  f"{rate:.2f}s/sample  eta {remaining / 60:.1f} min  "
                  f"obj {counters['obj_match']}/{counters['obj_probe']}")

    summary = summarise(arm, counters, latencies, confusion, confusion_dest,
                        noun_failures, parse_failures)
    del planner
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def ratio(numerator: int, denominator: int) -> Optional[float]:
    return round(numerator / denominator, 4) if denominator else None


def summarise(arm: str, counters: Counter, latencies: List[float],
              confusion: Counter, confusion_dest: Counter,
              noun_failures: List[Dict[str, Any]],
              parse_failures: List[int]) -> Dict[str, Any]:
    summary = {
        "arm": arm,
        "n": counters["n"],
        "missing_image": counters["missing_image"],
        "image_error": counters["image_error"],
        "parse_fail": counters["parse_fail"],
        "parse_fail_rate": ratio(counters["parse_fail"], counters["n"]),
        "empty_output": counters["empty_output"],
        "empty_output_rate": ratio(counters["empty_output"], counters["n"]),
        "count_match_rate": ratio(counters["count_match"], counters["count_probe"]),
        "order_match_rate": ratio(counters["order_match"], counters["order_probe"]),
        "obj_match_rate": ratio(counters["obj_match"], counters["obj_probe"]),
        "dest_match_rate": ratio(counters["dest_match"], counters["dest_probe"]),
        "instr_probe": counters["instr_probe"],
        "instr_exact_rate": ratio(counters["instr_exact"], counters["instr_probe"]),
        "instr_obj_rate": ratio(counters["instr_obj_ok"], counters["instr_probe"]),
        "mean_latency_s": round(sum(latencies) / len(latencies), 3) if latencies else None,
        "confusion_obj": [[g, p, c] for (g, p), c in confusion.most_common(12)],
        "confusion_dest": [[g, p, c] for (g, p), c in confusion_dest.most_common(8)],
        "sample_noun_failures": noun_failures[:8],
        "sample_parse_failures": parse_failures[:8],
    }
    print(f"\n--- {arm} ---")
    print(f"  samples            : {summary['n']}")
    print(f"  parse failures     : {summary['parse_fail']} ({summary['parse_fail_rate']})")
    print(f"  subtask count match: {summary['count_match_rate']}")
    print(f"  subtask order match: {summary['order_match_rate']}")
    print(f"  object noun match  : {summary['obj_match_rate']}   <- closed-loop ceiling")
    print(f"  destination match  : {summary['dest_match_rate']}")
    print(f"  empty output       : {summary['empty_output']} ({summary['empty_output_rate']})")
    print(f"  folded == annotation: {summary['instr_exact_rate']}  (n={summary['instr_probe']}, non-empty only)")
    print(f"  folded obj correct : {summary['instr_obj_rate']}  (n={summary['instr_probe']})")
    print(f"  mean latency       : {summary['mean_latency_s']}s")
    if summary["confusion_obj"]:
        print("  top obj confusions :")
        for gt, pred, count in summary["confusion_obj"][:8]:
            print(f"    {gt} -> {pred}  x{count}")
    return summary


def print_comparison(summaries: List[Dict[str, Any]]) -> None:
    if len(summaries) < 2:
        return
    print("\n================ comparison ================")
    header = f"{'metric':<24}" + "".join(f"{s['arm']:>14}" for s in summaries)
    print(header)
    print("-" * len(header))
    for key in ("n", "parse_fail_rate", "empty_output_rate", "count_match_rate",
                "order_match_rate", "obj_match_rate", "dest_match_rate",
                "instr_obj_rate", "instr_exact_rate", "mean_latency_s"):
        row = f"{key:<24}"
        for summary in summaries:
            value = summary.get(key)
            row += f"{'-' if value is None else value:>14}"
        print(row)
