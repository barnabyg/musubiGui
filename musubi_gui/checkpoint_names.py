"""Locate training saves using either legacy phase names or completed expert updates."""

import re
from pathlib import Path
from typing import Any


def expert_parts(name: str) -> tuple[str, str]:
    # Frozen plans may still use the older expert-before-step layout.
    stem, _, ending = name.rpartition("-step")
    return stem, "-" + ending.split("-", 1)[1] if "-" in ending else ""


def expert_step_name(final_name: str, offset: int, step: int) -> str:
    stem, expert = expert_parts(final_name)
    return f"{stem}-step{offset + step:08d}{expert}"


def training_saves(stage: dict[str, Any], output: Path, suffix: str, step_offset: int = 0) -> list[tuple[int, Path]]:
    """Return local step positions without inferring progress from a legacy phase identifier.

    A restored segment's interval saves are named by global step, `step_offset` more than the local step.
    """
    args = stage["args"]
    name = args[args.index("--output_name") + 1]
    total = int(args[args.index("--max_train_steps") + 1])
    offset = stage.get("training", {}).get("checkpoint_step_offset")
    stem, expert = expert_parts(name) if offset is not None else (name, "")
    saves = []
    pattern = re.compile(re.escape(stem) + r"-step(\d+)" + re.escape(expert + suffix))
    for path in output.glob(f"{stem}*{suffix}"):
        match = pattern.fullmatch(path.name)
        if match:
            step = int(match[1]) - (offset if offset is not None else step_offset)
        elif offset is None and path.name == name + suffix:
            step = total
        else:
            continue
        if 0 < step <= total:
            saves.append((step, path))
    return sorted(saves)
