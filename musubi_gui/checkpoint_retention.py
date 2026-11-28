"""Bound checkpoint history without pruning incomplete saves or restoration inputs."""

import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import Any

from musubi_gui.checkpoint_names import training_saves
from musubi_gui.run_paths import RunPaths
from musubi_gui.run_store import references_folder
from musubi_gui.safetensors_file import complete_safetensors
from musubi_gui.saved_state import inspect_state
from musubi_gui.settings import atomic_json, within_root
from musubi_gui.snapshots import digest_file
from musubi_gui.step_offset import numbers_continuously, segment_step_offset
from musubi_gui.wan_pair import phase_counts
from musubi_gui.wan_pair_runtime import is_paired


@dataclass
class Save:
    checkpoint: Path
    state: Path | None
    expert: str
    step: int
    optimizer_step: int


def _saves(run: dict[str, Any], validated: dict[str, tuple[object, Save]], cancelled: Event | None) -> list[Save]:
    """Only complete, named recipe saves enter retention; unknown files are preserved."""
    saves = []
    paths = RunPaths.from_record(run)
    root = paths.directory
    for stage in run["stages"]:
        args = stage.get("args", [])
        if stage["name"] != "train" or "--output_name" not in args:
            continue
        phase = stage.get("training", {})
        expert = phase.get("expert", "model")
        offset = segment_step_offset(run, stage)
        for step, checkpoint in training_saves(stage, root, ".safetensors", offset):
            if cancelled is not None and cancelled.is_set():
                return []
            try:
                within_root(checkpoint, [root])
                if checkpoint.is_symlink():
                    continue
                state_path = paths.state / (checkpoint.stem + "-state")
                if state_path.is_symlink() or state_path.is_junction():
                    continue
                files = [checkpoint, *sorted(state_path.rglob("*"))] if state_path.is_dir() else [checkpoint]
                stamp = tuple(
                    (str(file), file.stat().st_mtime_ns, file.stat().st_size) for file in files if file.is_file()
                )
                known = validated.get(str(checkpoint))
                if known and known[0] == stamp:
                    saves.append(known[1])
                    continue
                complete_safetensors(checkpoint)
                state: Path | None = None
                optimizer_step = step
                if run["job"]["config"].get("save_state"):
                    if is_paired(run) and not run["fixture"] and not (state_path / "scaler.pt").is_file():
                        continue
                    previous = run.get("pair_seals", {}).get(str(state_path))
                    inspected = inspect_state(run, state_path, previous, cancelled=cancelled)
                    if not inspected["valid"]:
                        continue
                    complete_safetensors(state_path / "model.safetensors")
                    if any(
                        digest_file(state_path / file, cancelled=cancelled) != expected
                        for file, expected in inspected["files"].items()
                    ):
                        continue
                    state = state_path
                    optimizer_step = inspected["optimizer_step"]
                # Global steps: paired phases start at their schedule position, restored segments after their offset.
                save = Save(checkpoint, state, expert, phase.get("start", offset) + step, optimizer_step)
                validated[str(checkpoint)] = (stamp, save)
                saves.append(save)
            except (OSError, ValueError):
                # The trainer may still be writing. Such a save never authorizes deletion.
                continue
    return saves


def retention_scope(runs: list[dict[str, Any]], run_id: str) -> list[dict[str, Any]]:
    """The Runs whose saves count together toward `run_id`'s limit: its training's line, or just itself.

    A training resumed in segments keeps the newest saves across its line by global step, under the latest
    segment's limit. Alternating Wan pairs, and chains with a segment restored before continuous numbering, keep
    counting each segment on its own, as a Run that was never resumed does.
    """
    from musubi_gui.run_chains import chain_of

    chain = chain_of(runs, run_id)
    by_id = {run["id"]: run for run in chain.segments}
    line = [by_id[member] for member in chain.line]
    if (
        len(line) < 2
        or run_id not in chain.line
        or any(is_paired(member) for member in line)
        or not all(numbers_continuously(member) for member in line[1:])
    ):
        return [by_id[run_id]]
    return line


def chain_retention_candidates(
    scope: list[dict[str, Any]], validated: dict[str, tuple[object, Save]], cancelled: Event | None = None
) -> dict[str, list[Save]]:
    """Per Run of a chain's line, the saves outside the newest across the whole line, by global step.

    The latest segment's limit applies: N historical saves plus the newest, as for a single Run.
    """
    limit = scope[-1]["job"].get("config", {}).get("keep_checkpoints", 0)
    if limit <= 0:
        return {run["id"]: [] for run in scope}
    saves = {run["id"]: _saves(run, validated, cancelled) for run in scope}
    steps = sorted({save.step for group in saves.values() for save in group})[-(limit + 1) :]
    return {run_id: [save for save in group if save.step not in steps] for run_id, group in saves.items()}


def retention_candidates(
    run: dict[str, Any], validated: dict[str, tuple[object, Save]], cancelled: Event | None = None
) -> tuple[list[Save], set[str]]:
    """Validate outside the RunStore transaction, then recheck protected references inside it."""
    limit = run["job"].get("config", {}).get("keep_checkpoints", 0)
    if limit <= 0:
        return [], set()
    saves = _saves(run, validated, cancelled)
    keep: set[str] = set()
    for expert in {save.expert for save in saves}:
        ordered = [save for save in saves if save.expert == expert]
        # One newest/final save plus N historical saves. A newer valid save establishes a safe boundary.
        steps = sorted({save.step for save in ordered})[-(limit + 1) :]
        keep.update(str(save.checkpoint) for save in ordered if save.step in steps)
    protected: set[str] = set()
    if is_paired(run):
        phases = [stage["training"] for stage in run["stages"] if stage.get("training")]
        for save in saves:
            if str(save.checkpoint) not in keep:
                continue
            phase = next(phase for phase in phases if phase["start"] < save.step <= phase["start"] + phase["steps"])
            for expert, count in phase_counts(phase, save.step - phase["start"]).items():
                if not count:
                    continue
                matches = [
                    candidate
                    for candidate in saves
                    if candidate.expert == expert and candidate.optimizer_step == count and candidate.step <= save.step
                ]
                if matches:
                    other = max(matches, key=lambda candidate: candidate.step)
                    protected.update((str(other.checkpoint), str(other.state)))
                elif run.get("pair_sources", {}).get(expert, {}).get("optimizer_step") != count:
                    # No proven counterpart: preserve history instead of destroying a possible recovery path.
                    return [], set()
    return [save for save in saves if str(save.checkpoint) not in keep], protected


def apply_retention(
    run: dict[str, Any], others: list[dict[str, Any]], candidates: list[Save], protected: set[str]
) -> None:
    """Run under the record transaction so a newly published restoration cannot race pruning.

    A durable journal precedes renaming; hidden quarantined saves cannot be offered for restore.
    Failed removal is retried at the next boundary and is visible in the Run's retention status.
    """
    paths = RunPaths.from_record(run)
    for root in (paths.directory, paths.state, paths.logs):
        if root.is_symlink() or root.is_junction():
            raise ValueError("Checkpoint retention refuses linked storage folders.")
        within_root(root, [paths.directory])
    paths.logs.mkdir(exist_ok=True)
    journal_file = paths.logs / "retention.json"
    journal: dict[str, Any] = (
        json.loads(journal_file.read_text(encoding="utf-8"))
        if journal_file.exists()
        else {
            "version": 1,
            "removed": [],
            "pending": [],
            "errors": [],
            "protected": [],
        }
    )
    if journal.get("version") != 1:
        raise ValueError("Unsupported retention journal; preserve it before repair.")
    protected_paths = set(protected)
    protected_paths.update(state["path"] for state in run.get("expert_states", {}).values())
    protected_paths.update(state["checkpoint"]["path"] for state in run.get("expert_states", {}).values())
    pending_stages = [stage for stage in run["stages"] if stage["status"] == "pending"]
    own_inputs = {
        "stages": pending_stages,
        "input_files": run.get("input_files", {}),
        "state_source": run.get("state_source"),
    }

    def is_protected(path: Path) -> bool:
        return (
            str(path) in protected_paths
            or references_folder(own_inputs, str(path))
            or any(references_folder(other, str(path)) for other in others)
        )

    blocked: list[str] = []
    for save in candidates:
        artifacts = [save.checkpoint, *([save.state] if save.state else [])]
        if any(is_protected(path) for path in artifacts):
            blocked.extend(path.name for path in artifacts)
            continue
        for path in artifacts:
            if path.name not in journal["pending"] and path.name not in journal["removed"]:
                journal["pending"].append(path.name)
    journal.update(
        errors=[],
        protected=blocked,
        counterpart_states=[save.state.name for save in candidates if save.state and str(save.state) in protected],
    )
    atomic_json(journal_file, journal)
    quarantine = paths.quarantine
    if quarantine.is_symlink() or quarantine.is_junction():
        raise ValueError("Checkpoint retention refuses linked quarantine storage.")
    # Retention also runs before the trainer has created its first checkpoint folder.
    quarantine.mkdir(parents=True, exist_ok=True)
    for name in list(journal["pending"]):
        if not isinstance(name, str) or Path(name).name != name or name.startswith("."):
            raise ValueError("Invalid retention journal path; nothing outside checkpoints may be removed.")
        if name.endswith("-state"):
            root = paths.state
        elif name.endswith(".safetensors"):
            root = paths.directory
        else:
            raise ValueError("Invalid retention journal entry; expected a checkpoint or saved state.")
        source = root / name
        target = quarantine / name
        try:
            if source.exists() and is_protected(source):
                journal["pending"].remove(name)
                journal["protected"].append(name)
                atomic_json(journal_file, journal)
                continue
            within_root(source, [root])
            within_root(target, [quarantine])
            if source.is_symlink() or source.is_junction() or target.is_symlink() or target.is_junction():
                raise ValueError("Retention refuses linked saved artifacts.")
            if source.exists():
                if target.exists():
                    raise ValueError("Retention quarantine already contains a different save.")
                try:
                    source.rename(target)
                except FileNotFoundError:
                    if source.exists():
                        raise
            if target.is_dir():
                shutil.rmtree(target)
            elif target.exists():
                target.unlink()
            journal["pending"].remove(name)
            journal["removed"].append(name)
        except (OSError, ValueError) as error:
            journal["errors"].append(f"Could not finish pruning {name}: {error}")
        atomic_json(journal_file, journal)
    run["retention"] = journal
    # Intentional removals must not masquerade as damaged checkpoints or missing saved states.
    removed = set(journal["removed"]) | set(journal["pending"])
    run["checkpoints"] = [path for path in run.get("checkpoints", []) if Path(path).name not in removed]
    run["saved_states"] = retained_states(run, run.get("saved_states", []))


def retained_states(run: dict[str, Any], states: list[dict[str, Any]]) -> list[dict[str, Any]]:
    removed = set(run.get("retention", {}).get("removed", [])) | set(run.get("retention", {}).get("pending", []))
    root = RunPaths.from_record(run).state
    identities = {
        hashlib.sha256((str(root / name) if is_paired(run) else name).encode()).hexdigest()[:24]
        for name in removed
        if name.endswith("-state")
    }
    counterpart_ids = {
        hashlib.sha256(str(root / name).encode()).hexdigest()[:24]
        for name in run.get("retention", {}).get("counterpart_states", [])
    }
    return [
        entry
        for entry in states
        if entry["id"] not in identities
        and not (
            entry["id"] in counterpart_ids
            and entry.get("error") == "The other expert's matching saved state is missing or invalid."
        )
        and not any(
            Path(source.get("path", "")).name in removed for source in entry.get("sources", {"model": entry}).values()
        )
    ]
