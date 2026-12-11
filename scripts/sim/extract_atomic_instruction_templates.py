"""Extract the official instruction template of every RoboCasa atomic task.

Reads robocasa's source statically (no simulator, no GPU): for each task in
`ATOMIC_TASK_DATASETS` it finds the env class, walks its method resolution
order inside the robocasa package, and takes the `ep_meta["lang"] = ...`
assignment of the nearest `get_ep_meta`. f-string fields are kept as
`{placeholders}` with the expression text, e.g. `{obj_lang}`.

The output complements `configs/atomic_instruction_catalog.json`, which holds
18 sentences captured from live envs. Templates are what a structured planner
fills: pick a task, substitute the object name, send the official sentence.

Usage (project root):

    python scripts/sim/extract_atomic_instruction_templates.py \
        --robocasa-root robocasa --output configs/atomic_instruction_templates.json
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def _registry_tasks(registry: Path) -> Tuple[List[str], Dict[str, List[str]], Dict[str, int]]:
    tree = ast.parse(registry.read_text(encoding="utf-8"))
    atomic: List[str] = []
    targets: Dict[str, List[str]] = {}
    horizons: Dict[str, int] = {}
    for node in tree.body:
        if not (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)):
            continue
        name = node.targets[0].id
        if name == "ATOMIC_TASK_DATASETS":
            for kw in node.value.keywords:
                atomic.append(kw.arg)
                for sub in kw.value.keywords:
                    if sub.arg == "horizon":
                        horizons[kw.arg] = sub.value.value
        elif name == "TARGET_TASKS":
            for kw in node.value.keywords:
                if isinstance(kw.value, ast.List):
                    targets[kw.arg] = [e.value for e in kw.value.elts]
    return atomic, targets, horizons


def _render(node: ast.AST, src: str) -> str:
    """f-string -> template text with {expr} placeholders; plain str -> itself."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        out = []
        for part in node.values:
            if isinstance(part, ast.Constant):
                out.append(str(part.value))
            else:
                out.append("{" + ast.get_source_segment(src, part.value) + "}")
        return "".join(out)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _render(node.left, src) + _render(node.right, src)
    return "<dynamic: " + (ast.get_source_segment(src, node) or "?") + ">"


def _lang_assignments(func: ast.FunctionDef, src: str) -> List[str]:
    found = []
    for node in ast.walk(func):
        if not isinstance(node, ast.Assign):
            continue
        for tgt in node.targets:
            if (isinstance(tgt, ast.Subscript) and isinstance(tgt.slice, ast.Constant)
                    and tgt.slice.value == "lang"):
                found.append(_render(node.value, src))
    return found


def _index_classes(env_root: Path) -> Dict[str, Tuple[ast.ClassDef, str, str]]:
    index = {}
    for path in env_root.rglob("*.py"):
        src = path.read_text(encoding="utf-8")
        for node in ast.parse(src).body:
            if isinstance(node, ast.ClassDef):
                index[node.name] = (node, src, str(path))
    return index


def _template_for(name: str, index) -> Tuple[Optional[List[str]], Optional[str], List[str]]:
    """Nearest get_ep_meta lang assignment along the (single-file-resolvable) bases."""
    chain: List[str] = []
    todo = [name]
    while todo:
        cls = todo.pop(0)
        if cls not in index:
            continue
        chain.append(cls)
        node, src, path = index[cls]
        for item in node.body:
            if isinstance(item, ast.FunctionDef) and item.name == "get_ep_meta":
                langs = [s for s in _lang_assignments(item, src)]
                # The novel-instruction branch formats a CSV row; drop it.
                langs = [s for s in langs if "novel_instructions" not in s]
                if langs:
                    return langs, path, chain
        todo.extend(b.id for b in node.bases if isinstance(b, ast.Name))
    return None, None, chain


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robocasa-root", type=Path, default=Path("robocasa"),
                    help="the robocasa source checkout (contains robocasa/utils/...)")
    ap.add_argument("--output", type=Path,
                    default=Path("configs/atomic_instruction_templates.json"))
    args = ap.parse_args()

    pkg = args.robocasa_root / "robocasa"
    atomic, targets, horizons = _registry_tasks(pkg / "utils" / "dataset_registry.py")
    index = _index_classes(pkg / "environments")
    atomic_seen = set(targets.get("atomic_seen", []))

    entries = []
    for task in atomic:
        langs, path, chain = _template_for(task, index)
        entries.append({
            "task_name": task,
            "templates": langs or [],
            "in_atomic_seen_18": task in atomic_seen,
            "official_horizon": horizons.get(task),
            "defined_in": str(Path(path).relative_to(args.robocasa_root)) if path else None,
            "class_chain": chain,
        })

    out = {
        "schema_version": 1,
        "description": ("Official instruction template of each RoboCasa atomic task, "
                        "extracted statically from the robocasa source by "
                        "scripts/sim/extract_atomic_instruction_templates.py. Placeholders "
                        "keep the f-string expression, e.g. {obj_lang}. Several templates "
                        "for one task mean the env picks one per episode (e.g. by door side)."),
        "n_tasks": len(entries),
        "tasks": entries,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    missing = [e["task_name"] for e in entries if not e["templates"]]
    print(f"{len(entries)} atomic tasks, {len(entries) - len(missing)} with templates "
          f"-> {args.output}")
    if missing:
        print("no template found for:", ", ".join(missing))


if __name__ == "__main__":
    main()
