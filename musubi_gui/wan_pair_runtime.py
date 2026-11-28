"""Validate phase outputs and keep paired checkpoints/state tied to their training schedule."""

import hashlib
from pathlib import Path
from typing import Any

from musubi_gui.checkpoint_names import training_saves
from musubi_gui.run_paths import RunPaths
from musubi_gui.safetensors_file import complete_safetensors
from musubi_gui.saved_state import inspect_state
from musubi_gui.settings import within_root
from musubi_gui.snapshots import digest_file
from musubi_gui.wan_pair import PAIRED_RECIPE, phase_counts
from musubi_gui.wan_pair_plan import argument


def is_paired(run: dict[str, Any]) -> bool:
    return bool(run["job"].get("family") == "wan" and run["job"].get("config", {}).get("recipe") == PAIRED_RECIPE)


def reusable_pair_inputs(run: dict[str, Any]) -> dict[str, str]:
    """Older paired segments mixed their starting saves into the frozen dataset input list.

    All segments share the output root. Only discard files in the Run layout's LoRA and
    optimizer-state locations. The phase reading a save verifies it against its own seal.
    """
    root = Path(run["directory"]).parent
    files = {}
    for name, digest in run["input_files"].items():
        path = Path(name)
        if path.is_relative_to(root):
            parts = path.relative_to(root).parts
            if len(parts) == 2 and path.suffix == ".safetensors":
                continue
            if len(parts) >= 4 and parts[1] == "state" and parts[2].endswith("-state"):
                continue
        files[name] = digest
    return files


def stage_log(stage: dict[str, Any]) -> str:
    if stage.get("preview_step") is not None:
        return f"generate-preview-{stage['preview_step']:08d}.log"
    phase = stage.get("training")
    return f"train-{phase['expert']}-{phase['start']:08d}.log" if phase else f"{stage['name']}.log"


def sealed_state(run: dict[str, Any], directory: Path, expected: int) -> dict[str, Any]:
    if not run["fixture"]:
        scaler = within_root(directory / "scaler.pt", [directory])
        if not scaler.is_file() or not scaler.stat().st_size:
            raise ValueError("Incomplete FP16 expert state: the gradient scaler is required for continuation.")
    previous = run.get("pair_seals", {}).get(str(directory))
    state = inspect_state(run, directory, previous)
    if not state["valid"]:
        raise ValueError(state["error"])
    if state["optimizer_step"] != expected:
        raise ValueError(f"Expert state has optimizer step {state['optimizer_step']}; expected {expected}.")
    # Include scaler and every RNG/custom state, not only the four required files.
    files = {
        file.relative_to(directory).as_posix(): digest_file(within_root(file, [directory]))
        for file in directory.rglob("*")
        if file.is_file()
    }
    if previous and files != previous["files"]:
        raise ValueError("Expert saved state changed after it was recorded.")
    return {**state, "files": files}


def validate_phase_input(run: dict[str, Any], stage: dict[str, Any]) -> None:
    phase = stage["training"]
    args = stage["args"]
    before = phase[f"{phase['expert']}_before"]
    if before:
        if "--resume" not in args:
            raise ValueError("The expert's previous training state is missing; refusing to restart it.")
        path = argument(args, "--resume")
        if Path(path).is_relative_to(Path(run["directory"])):
            if path not in run.get("pair_seals", {}):
                raise ValueError("The previous expert phase has no validated saved state.")
            sealed_state(run, Path(path), before)
        else:
            source = run["pair_sources"][phase["expert"]]
            if source["path"] != path or source["optimizer_step"] != before:
                raise ValueError("The restored expert phase does not match its selected saved state.")
            for name, expected_hash in source["files"].items():
                if digest_file(Path(path) / name) != expected_hash:
                    raise ValueError("Paired expert state changed before training.")


def finish_phase(run: dict[str, Any], stage: dict[str, Any]) -> dict[str, Any]:
    phase = stage["training"]
    expected = phase[f"{phase['expert']}_before"] + phase["steps"]
    checkpoint = Path(phase["checkpoint"])
    complete_safetensors(checkpoint)
    directory = RunPaths.from_record(run).state / (argument(stage["args"], "--output_name") + "-state")
    state = sealed_state(run, directory, expected)
    state["checkpoint"] = {"path": str(checkpoint), "steps": expected, "sha256": digest_file(checkpoint)}
    return state


def paired_saved_states(run: dict[str, Any]) -> list[dict[str, Any]]:
    """Pair each available phase/interval save with the other expert's most recent prior state."""
    previous = {entry["id"]: entry for entry in run.get("saved_states", [])}
    latest = dict(run.get("pair_sources", {}))
    results = []
    paths = RunPaths.from_record(run)
    for stage in run["stages"]:
        phase = stage.get("training")
        if not phase:
            continue
        for steps, directory in training_saves(stage, paths.state, "-state"):
            identity = hashlib.sha256(str(directory).encode()).hexdigest()[:24]
            entry: dict[str, Any] = {
                "id": identity,
                "name": f"Paired schedule step {phase['start'] + steps}",
                "valid": False,
                "error": "",
                "paired": True,
                "schedule_step": phase["start"] + steps,
                "optimizer_step": phase["start"] + steps,
                "interval": phase["interval"],
            }
            checkpoint = paths.directory / (directory.name.removesuffix("-state") + ".safetensors")
            old = previous.get(identity, {})
            try:
                expected = phase[f"{phase['expert']}_before"] + steps
                if not checkpoint.exists():
                    continue
                state = sealed_state(run, directory, expected)
                complete_safetensors(checkpoint)
                state["checkpoint"] = {"path": str(checkpoint), "steps": expected, "sha256": digest_file(checkpoint)}
                known = old.get("sources", {}).get(phase["expert"])
                if known and (known["files"] != state["files"] or known["checkpoint"] != state["checkpoint"]):
                    raise ValueError("Expert saved state changed after it was recorded.")
                # A later complete state is self-contained. A missing older counterpart must
                # not prevent reconstructing a later complete pair from two valid states.
                latest = {**latest, phase["expert"]: state}
                sources = dict(latest)
                counts = phase_counts(phase, steps)
                if phase.get("per_expert"):
                    entry["name"] = (
                        f"Paired step {counts['low']}"
                        if counts["low"] == counts["high"]
                        else f"Paired recovery: low {counts['low']} / high {counts['high']}"
                    )
                if any(
                    count and sources.get(expert, {}).get("optimizer_step") != count for expert, count in counts.items()
                ):
                    continue
                if any(
                    not Path(source["path"]).is_dir() or not Path(source["checkpoint"]["path"]).is_file()
                    for source in sources.values()
                ):
                    continue
                for source in sources.values():
                    for path, expected_hash in source["files"].items():
                        if digest_file(Path(source["path"]) / path) != expected_hash:
                            raise ValueError("A paired expert's saved state changed after it was recorded.")
                if old.get("sources") and old["sources"] != sources:
                    raise ValueError("Paired saved state changed after it was recorded.")
                entry.update(valid=True, sources=sources, counts=counts)
            except (OSError, ValueError) as error:
                if not directory.exists() or not checkpoint.exists():
                    continue
                if old.get("sources"):
                    entry["sources"] = old["sources"]
                entry.update(valid=False, error=str(error))
            results.append(entry)
    return results


def sampling_pair(run: dict[str, Any], stage: dict[str, Any]) -> dict[str, Any]:
    result = {}
    for expert, flag in [("low", "--lora_weight"), ("high", "--lora_weight_high_noise")]:
        state = run.get("expert_states", {}).get(expert) or run.get("pair_sources", {}).get(expert)
        if flag not in stage["args"] and stage.get("preview_step") is not None and not state:
            key = f"wan_{expert}"
            result[expert] = {
                "steps": 0,
                "base": True,
                "identity": run.get("provenance", {}).get("models", {}).get(key),
            }
            continue
        path = argument(stage["args"], flag)
        checkpoint = state.get("checkpoint") if state else None
        if not checkpoint or checkpoint["path"] != path or digest_file(Path(path)) != checkpoint["sha256"]:
            raise ValueError(f"The trained {expert}-noise checkpoint is missing or changed; paired sampling stopped.")
        result[expert] = checkpoint
    return result
