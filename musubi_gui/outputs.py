"""Persistent output discovery, constrained file delivery and factual run comparison."""

import hashlib
import json
import mimetypes
import re
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from musubi_gui import comfyui_export
from musubi_gui.media_probe import inspect
from musubi_gui.preview import preview_step
from musubi_gui.redaction import redact
from musubi_gui.resume_dataset import dataset_changes
from musubi_gui.run_chains import StepRange, chain_of, step_range
from musubi_gui.run_deletion import output_index_file
from musubi_gui.run_paths import RunPaths
from musubi_gui.runs import RunService
from musubi_gui.safetensors_file import complete_safetensors
from musubi_gui.settings import atomic_json, load_settings, training_settings, within_root
from musubi_gui.snapshots import digest_file
from musubi_gui.step_offset import numbers_continuously
from musubi_gui.wan_pair_runtime import is_paired

_lock = threading.RLock()
IMAGES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif"}
VIDEOS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
AUDIO = {".aac", ".flac", ".m4a", ".mp3", ".ogg", ".opus", ".wav"}
CHECKPOINTS = {".safetensors", ".pt", ".pth", ".ckpt"}
# How each family's in-run previews relate to the trained model.
PREVIEW_SCOPE = {"wan": "low-noise expert only", "h3": "H3", "qwen21": "Qwen-Image 2.1", "flux2": "FLUX.2 dev"}
BEING_DELETED = "This Run is being deleted, so its outputs are no longer offered."
WINDOWS_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"{port}{n}" for port in ["COM", "LPT"] for n in range(1, 10))}


def download_name(job: dict[str, Any], file: Path) -> str:
    """Name downloads after the frozen job, including checkpoints with legacy ID-based names."""
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", str(job.get("name", ""))).strip(" .")[:120].strip(" .") or "job"
    if name.split(".")[0].strip().upper() in WINDOWS_RESERVED:
        name = "_" + name
    source = file.stem
    step = re.search(r"-step(\d+)(?:-(low|high))?$", source)
    tag = f"-step{int(step[1])}" if step else ""
    phase = re.search(r"-(low|high)-phase(\d+)(?:-step\d+)?$", source)
    if step and step[2]:
        tag = f"-step{step[1]}-{step[2]}"
    elif phase:
        tag = f"-{phase[1]}-phase{int(phase[2])}{tag}"
    elif expert := re.search(r"-(low|high)-step\d+$", source):
        tag = f"-{expert[1]}{tag}"
    elif source.endswith(("-low-source", "-high-source")):
        tag = "-" + source.rsplit("-", 2)[1] + "-source"
    return f"{name}-r{job.get('revision', 0)}{tag}{file.suffix}"


def output_step(entry: dict[str, Any], run: dict[str, Any], steps: StepRange) -> int:
    """The global step an output was made at, to order a chain's outputs as one training.

    Previews and interval saves carry their step; a final save or sample belongs to the segment's target and a
    copied source checkpoint to its start. Segments restored before continuous numbering count their own steps.
    """
    shift = steps.start if steps.legacy and not is_paired(run) else 0
    preview = (entry.get("metadata") or {}).get("preview") or {}
    path = Path(entry["path"])
    if "step" in preview:
        return int(preview["step"]) + shift
    if path.parent.name == "sample" and (step := preview_step(path)) is not None:
        return step + shift
    source = path.stem
    if source.endswith(("-low-source", "-high-source")):
        return steps.start
    if path.suffix.lower() in CHECKPOINTS and (match := re.search(r"-step(\d+)(?:-(low|high))?$", source)):
        return int(match[1]) + shift
    return steps.target


def comfyui_copy(run_id: str, identity: str, destination: Path) -> dict[str, Any]:
    return {
        "name": destination.name,
        "bytes": destination.stat().st_size,
        "file_url": f"/api/runs/{run_id}/outputs/{identity}/comfyui",
    }


def output_id(run_id: str, relative: str) -> str:
    return hashlib.sha256((run_id + "\0" + relative).encode()).hexdigest()[:32]


def mark_missing(entry: dict[str, Any]) -> None:
    # Users routinely discard interval LoRAs after reviewing previews. Keep their index history.
    interval = re.search(r"-step\d+(?:-(?:low|high))?\.safetensors$", entry["path"], re.IGNORECASE)
    entry.update(
        status="missing",
        error=None if interval else "Output is missing or moved. Restore its original location and refresh.",
    )


def supported_output(relative: Path) -> bool:
    if relative.is_absolute() or not relative.parts or {"..", ".retention"}.intersection(relative.parts):
        return False
    folder = relative.parts[0]
    suffix = relative.suffix.lower()
    if len(relative.parts) == 1:
        return suffix in CHECKPOINTS
    return folder == "samples" and suffix in IMAGES | VIDEOS | AUDIO


def _scrub(value: Any) -> Any:
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, dict):
        return {key: _scrub(child) for key, child in value.items()}
    if isinstance(value, list):
        return [_scrub(child) for child in value]
    return value


def checkpoint_metadata(file: Path) -> dict[str, Any]:
    """Read only bounded safetensors JSON; never unpickle a training artifact."""
    result: dict[str, Any] = {
        "training_state": False,
        "note": "A checkpoint alone does not establish complete/resumable optimizer state.",
    }
    if file.suffix.lower() != ".safetensors":
        return {
            **result,
            "checkpoint": {},
            "note": "Legacy artifact: contents are not loaded; resumability is unestablished.",
        }
    header = complete_safetensors(file)
    tensors = [value for key, value in header.items() if key != "__metadata__"]
    metadata = header.get("__metadata__", {})
    return {**result, "checkpoint": _scrub(metadata), "tensor_count": len(tensors)}


class OutputBrowser:
    def __init__(self, service: RunService):
        self.service = service
        self.root = service.root / "output-index"

    def _index(self, run_id: str) -> Path:
        return output_index_file(self.service.root, run_id)

    def _load(self, run_id: str) -> dict[str, dict[str, Any]]:
        file = self._index(run_id)
        if not file.exists():
            return {}
        data = json.loads(file.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("version") != 1 or data.get("run_id") != run_id:
            raise ValueError("Unsupported output-index format. Preserve it and use a compatible application.")
        entries = data.get("outputs")
        if not isinstance(entries, dict):
            raise ValueError("Output index is unreadable. Preserve it before repair.")
        for identity, entry in entries.items():
            if (
                not isinstance(entry, dict)
                or not isinstance(entry.get("path"), str)
                or identity != output_id(run_id, entry["path"])
            ):
                raise ValueError("Output index identity mismatch. Preserve it before repair.")
        return dict(entries)

    def _directory(self, run: dict[str, Any]) -> Path:
        original = str(run.get("settings", {}).get("output_root", ""))
        current = load_settings(self.service.root).output_root
        if not original or not current or not Path(original).is_absolute() or not Path(current).is_absolute():
            raise HTTPException(403, "Output access requires both the recorded and current absolute output roots.")
        try:
            directory = within_root(Path(run["directory"]), [Path(original)])
            return within_root(directory, [Path(current)])
        except ValueError as error:
            raise HTTPException(
                403,
                "This run is outside the current or recorded output root. Restore the original root in Settings to inspect it.",
            ) from error

    def _file(self, run: dict[str, Any], relative: str) -> Path:
        directory = self._directory(run)
        try:
            path = Path(relative)
            file = within_root(directory / path, [directory])
            if not all(supported_output(candidate) for candidate in (path, file.relative_to(directory))):
                raise ValueError("Unsupported output location.")
            return file
        except (ValueError, IndexError) as error:
            raise HTTPException(403, "Output path escapes its run or uses an unsupported location.") from error

    def scan(self, run_id: str) -> dict[str, Any]:
        with _lock:
            run = self.service.get(run_id)
            if run["status"] == "deleting":
                return self._result(run, {}, [BEING_DELETED])
            entries = self._load(run_id)
            if run.get("removed_duplicates") or run.get("retention"):
                # Deduplication intentionally removes interval-save aliases.
                # They may have been observed while training, but are not missing outputs.
                removed = (
                    set(run.get("removed_duplicates", []))
                    | set(run.get("retention", {}).get("removed", []))
                    | set(run.get("retention", {}).get("pending", []))
                )
                entries = {
                    identity: entry
                    for identity, entry in entries.items()
                    if not removed.intersection(Path(entry["path"]).parts)
                }
            warnings = []
            try:
                directory = self._directory(run)
            except HTTPException as error:
                for entry in entries.values():
                    entry.update(status="blocked", error=str(error.detail))
                return self._result(run, entries, [str(error.detail)])
            candidates: set[str] = set(entries)
            paths = RunPaths(directory)
            try:
                for files in (directory.glob("*"), paths.samples.rglob("*")):
                    for file in files:
                        path = file.relative_to(directory)
                        if file.is_file() and supported_output(path):
                            relative = path.as_posix()
                            identity = output_id(run_id, relative)
                            candidates.add(identity)
                            entries.setdefault(
                                identity, {"id": identity, "run_id": run_id, "path": relative, "name": file.name}
                            )
            except OSError:
                warnings.append(
                    "Some output folders could not be read. Restore permissions and refresh; known entries are retained."
                )
            for identity in sorted(candidates):
                entry = entries[identity]
                try:
                    file = self._file(run, entry["path"])
                    if not file.is_file():
                        mark_missing(entry)
                        continue
                    stat = file.stat()
                    stamp = f"{stat.st_mtime_ns}:{stat.st_size}"
                    suffix = file.suffix.lower()
                    kind = (
                        "checkpoint"
                        if suffix in CHECKPOINTS
                        else "image"
                        if suffix in IMAGES
                        else "video"
                        if suffix in VIDEOS
                        else "audio"
                    )
                    entry.update(
                        kind=kind,
                        bytes=stat.st_size,
                        modified_ms=stat.st_mtime_ns // 1_000_000,
                        file_url=f"/api/runs/{run_id}/outputs/{identity}/file",
                    )
                    if not stat.st_size:
                        raise ValueError("Output is empty; its producer may still be writing it.")
                    if entry.get("stamp") != stamp or entry.get("status") != "available":
                        metadata = checkpoint_metadata(file) if kind == "checkpoint" else inspect(file)
                        if file.parent == paths.previews and kind != "checkpoint":
                            step = preview_step(file)
                            if step is not None:
                                metadata["preview"] = {
                                    "step": step,
                                    "scope": PREVIEW_SCOPE.get(run["job"]["family"], "H3"),
                                    "prompt": run["job"]["config"].get("sample_prompt", ""),
                                    "seed": run["job"]["config"].get("seed"),
                                    "counter": (
                                        "total optimizer updates"
                                        if numbers_continuously(run)
                                        else "segment optimizer updates"
                                    ),
                                }
                                entry["name"] = f"Step {step} preview · {metadata['preview']['scope']}"
                        entry.update(metadata=_scrub(metadata), stamp=stamp)
                        if kind == "video" and run["job"].get("family") == "h3" and not metadata.get("audio"):
                            raise ValueError(
                                "H3 T2VA sample has no decodable audio stream. Video-only output does not establish complete joint audio/video sampling."
                            )
                    entry.update(status="available", error=None)
                    recorded_sample = next(
                        (sample for sample in run.get("samples", []) if sample["path"] == str(file)), None
                    )
                    if recorded_sample and recorded_sample.get("preview_step") is not None:
                        step = recorded_sample["preview_step"]
                        pair = recorded_sample.get("lora_pair", {})
                        scope = f"paired Wan · low {pair.get('low', {}).get('steps', 0)} / high {pair.get('high', {}).get('steps', 0)} trained steps"
                        entry["metadata"]["preview"] = {
                            "step": step,
                            "scope": scope,
                            "counter": "total schedule optimizer updates",
                        }
                        entry["name"] = f"Step {step} preview · {scope}"
                    if kind != "checkpoint" and recorded_sample and recorded_sample.get("lora_pair"):
                        if recorded_sample.get("sha256") and digest_file(file) != recorded_sample["sha256"]:
                            entry["metadata"].pop("lora_pair", None)
                            entry["metadata"].pop("preview", None)
                            entry["name"] = file.name
                            entry["metadata"]["provenance_note"] = (
                                "Sample changed after generation; the recorded LoRA pair cannot be attributed to this file."
                            )
                        else:
                            entry["metadata"]["lora_pair"] = recorded_sample["lora_pair"]
                except HTTPException as error:
                    entry.update(status="blocked", error=str(error.detail))
                except PermissionError:
                    entry.update(status="unreadable", error="Output is unreadable. Restore permissions and refresh.")
                except FileNotFoundError:
                    mark_missing(entry)
                except (ValueError, OSError, TypeError, KeyError) as error:
                    entry.update(status="incomplete", error=redact(str(error)))
                except Exception as error:
                    # PyAV/Pillow expose several decoder exception classes. No source file is changed.
                    entry.update(
                        status="incomplete",
                        error=f"Output cannot be decoded ({type(error).__name__}). It may still be writing; refresh or inspect its producer log.",
                    )
            self.root.mkdir(parents=True, exist_ok=True)
            atomic_json(self._index(run_id), {"version": 1, "run_id": run_id, "outputs": entries})
            return self._result(run, entries, warnings)

    def _result(self, run: dict[str, Any], entries: dict[str, dict[str, Any]], warnings: list[str]) -> dict[str, Any]:
        pair: dict[str, Any] | None = None
        if is_paired(run):
            states = {**run.get("pair_sources", {}), **run.get("expert_states", {})}
            pair = {}
            for expert in ("low", "high"):
                checkpoint = states.get(expert, {}).get("checkpoint", {})
                match = next(
                    (
                        entry
                        for entry in entries.values()
                        if checkpoint.get("path") and Path(run["directory"]) / entry["path"] == Path(checkpoint["path"])
                    ),
                    None,
                )
                pair[expert] = {
                    "steps": checkpoint.get("steps", 0),
                    "output": match,
                    "source_path": checkpoint.get("path"),
                }
            # Missing experts are expected until training has ended.
            if run["status"] in {"completed", "failed", "stopped", "cancelled", "interrupted"} and not all(
                pair[expert]["output"] and pair[expert]["output"]["status"] == "available" for expert in ("low", "high")
            ):
                warnings = [
                    *warnings,
                    "The paired LoRA outputs are incomplete in this Run. Inspect both expert checkpoints and any source Run before using them together.",
                ]
        outputs = sorted(entries.values(), key=lambda entry: entry["path"])
        if run["job"]["family"] in comfyui_export.FAMILIES:
            outputs = [self._with_comfyui(run, entry) for entry in outputs]
        return {
            "run_id": run["id"],
            "job": run["job"],
            "status": run["status"],
            "comfyui_state": run.get("comfyui_state"),
            "comfyui_error": run.get("comfyui_error"),
            "outputs": outputs,
            "warnings": warnings,
            "note": "These files belong to this Run.",
            "lora_pair": pair,
        }

    def _with_comfyui(self, run: dict[str, Any], entry: dict[str, Any]) -> dict[str, Any]:
        """Adds the LoRA's current ComfyUI copy, which isn't stored in the index: it changes on its own."""
        if entry.get("kind") != "checkpoint" or not entry["path"].lower().endswith(".safetensors"):
            return entry
        directory = Path(run["directory"])
        source = directory / entry["path"]
        destination = comfyui_export.comfyui_path(directory, source)
        if not comfyui_export.is_current(source, destination):
            return entry
        try:
            return {**entry, "comfyui": comfyui_copy(run["id"], entry["id"], destination)}
        except FileNotFoundError:
            return entry  # Removed since the check, with its Run or by hand.

    def scan_chain(self, run_id: str) -> dict[str, Any]:
        """The outputs of every segment of `run_id`'s training, ordered by global step.

        The training is its chain's line, or a side branch's own history. Each output keeps its own Run and file
        URL, and gains `segment` and `step`; `job`, `status` and the paired LoRA are the latest segment's. A Run
        never resumed lists exactly what `scan` does, plus `segments` and `latest`.
        """
        chain = chain_of(self.service.list(), run_id)
        ids = chain.lineage(run_id)
        records = {member["id"]: member for member in chain.segments}
        positions = {member["id"]: index for index, member in enumerate(chain.segments, start=1)}
        outputs: list[dict[str, Any]] = []
        warnings: list[str] = []
        segments = []
        result: dict[str, Any] = {}
        if len(ids) == 1:
            result = self.scan(run_id)
            segment = {"run_id": run_id, "position": positions[run_id], "revision": result["job"].get("revision", 0)}
            return {**result, "segments": [{**segment, "status": result["status"]}], "latest": run_id}
        for member in ids:
            result = self.scan(member)
            run = records[member]
            segment = {
                "run_id": member,
                "position": positions[member],
                "revision": run["job"].get("revision", 0),
                "status": result["status"],
            }
            segments.append(segment)
            steps = step_range(run)
            outputs += [
                {**entry, "segment": segment, "step": output_step(entry, run, steps)} for entry in result["outputs"]
            ]
            warnings += [warning for warning in result["warnings"] if warning not in warnings]
        outputs.sort(key=lambda entry: (entry["step"], entry["segment"]["position"], entry["path"]))
        return {
            **result,
            "run_id": run_id,
            "outputs": outputs,
            "warnings": warnings,
            "note": f"These files belong to the {len(ids)} segments of this training.",
            "segments": segments,
            "latest": ids[-1],
        }

    def _entry(self, run_id: str, identity: str) -> tuple[dict[str, Any], dict[str, Any]]:
        run = self.service.get(run_id)
        if run["status"] == "deleting":
            raise HTTPException(404, BEING_DELETED)
        self._directory(run)
        entries = self._load(run_id)
        if identity not in entries:
            self.scan(run_id)
            entries = self._load(run_id)
        if identity not in entries:
            raise HTTPException(404, "Output not found. Refresh the output browser.")
        return run, entries[identity]

    def _comfyui_source(self, run_id: str, identity: str) -> tuple[dict[str, Any], Path, Path]:
        run, entry = self._entry(run_id, identity)
        if run["job"]["family"] not in comfyui_export.FAMILIES:
            raise ValueError("ComfyUI copies are made for Qwen-Image 2.1 LoRAs only.")
        source = self._file(run, entry["path"])
        if entry.get("kind") != "checkpoint" or source.suffix.lower() != ".safetensors" or not source.is_file():
            raise ValueError("Choose an available LoRA checkpoint to convert for ComfyUI.")
        return run, source, comfyui_export.comfyui_path(self._directory(run), source)

    def comfyui(self, run_id: str, identity: str) -> dict[str, Any]:
        """Convert once per LoRA write; a later write of the same name converts again."""
        # Converting takes seconds to minutes, so it holds its own lock and never holds up output scans.
        with comfyui_export.conversion_lock:
            _, source, destination = self._comfyui_source(run_id, identity)
            if not comfyui_export.is_current(source, destination):
                settings = training_settings(self.service.root, fixture_mode=self.service.fixture_mode)
                comfyui_export.convert(settings, source, destination)
                if self.service.get(run_id)["status"] == "deleting":
                    # Deletion began while converting; leave nothing behind in the Run folder.
                    destination.unlink(missing_ok=True)
                    raise HTTPException(404, BEING_DELETED)
            return comfyui_copy(run_id, identity, destination)

    def comfyui_file(self, run_id: str, identity: str) -> FileResponse:
        run, source, destination = self._comfyui_source(run_id, identity)
        if not destination.is_file():
            raise HTTPException(404, "Convert this LoRA for ComfyUI first.")
        name = download_name(run["job"], source)
        return FileResponse(
            destination,
            media_type="application/octet-stream",
            filename=f"{Path(name).stem}-comfyui{source.suffix}",
        )

    def file(self, run_id: str, identity: str, download: bool) -> FileResponse:
        run, entry = self._entry(run_id, identity)
        file = self._file(run, entry["path"])
        if not file.is_file():
            raise HTTPException(404, "Output is missing or moved; restore its original location.")
        kind = entry.get("kind")
        attachment = download or kind == "checkpoint" or entry.get("status") != "available"
        return FileResponse(
            file,
            media_type="application/octet-stream"
            if attachment
            else mimetypes.guess_type(file.name)[0] or "application/octet-stream",
            filename=(download_name(run["job"], file) if kind == "checkpoint" else file.name) if attachment else None,
        )


def _job_view(job: dict[str, Any]) -> dict[str, Any]:
    """A Run from before job dataset lists records one dataset_id, so only a real difference shows as a change."""
    view = {key: value for key, value in job.items() if key not in {"version", "dataset_id"}}
    if "dataset_id" in job:
        view["datasets"] = [{"dataset_id": job["dataset_id"], "repeats": None}] if job["dataset_id"] else []
    return view


def _item_view(item: dict[str, Any]) -> dict[str, Any]:
    """An item as compared: its id already includes its dataset, which the job lists, and where a Run or segment
    keeps its own copy says nothing about the item."""
    view = {key: value for key, value in item.items() if key not in {"dataset_id", "snapshot_path"}}
    if isinstance(view.get("audio"), dict):
        view["audio"] = {key: value for key, value in view["audio"].items() if key != "snapshot_path"}
    return view


def _comparison_view(run: dict[str, Any]) -> dict[str, Any]:
    manifest = {key: value for key, value in run.get("manifest", {}).items() if key != "datasets"}
    items = [_item_view(item) for item in manifest.get("items", [])]
    return dict(
        _scrub(
            {
                "job": _job_view(run.get("job", {})),
                "settings": run.get("settings", {}),
                "dataset": {
                    **manifest,
                    "items": {str(item.get("id", item.get("path", index))): item for index, item in enumerate(items)},
                },
                "provenance": run.get("provenance", {}),
            }
        )
    )


def compare_runs(first: dict[str, Any], second: dict[str, Any]) -> dict[str, Any]:
    changes = []

    def compare(before: Any, after: Any, path: str) -> None:
        if isinstance(before, dict) and isinstance(after, dict):
            for key in sorted(set(before) | set(after)):
                compare(before.get(key), after.get(key), f"{path}.{key}" if path else key)
        elif before != after:
            changes.append({"path": path, "before": before, "after": after})

    compare(_comparison_view(first), _comparison_view(second), "")
    return {
        "before": first["id"],
        "after": second["id"],
        "changes": changes,
        # Caption and media differences between the two snapshots, counted, such as a resumed segment's.
        "dataset": dataset_changes(first.get("manifest", {}), second.get("manifest", {}))["summary"],
        "quality_ranking": None,
        "note": "This compares what each Run recorded as its inputs, not the quality of its results.",
    }


@contextmanager
def output_errors() -> Iterator[None]:
    try:
        yield
    except ValueError as error:
        raise HTTPException(409, str(error)) from error
    except OSError as error:
        raise HTTPException(
            500,
            "Output records could not be read or saved. Check state permissions and free disk; source outputs are preserved.",
        ) from error


def output_router(service: RunService) -> APIRouter:
    router = APIRouter(prefix="/api/runs")
    browser = OutputBrowser(service)

    @router.get("/{run_id}/outputs")
    def outputs(run_id: str, chain: bool = False) -> dict[str, Any]:
        with output_errors():
            return browser.scan_chain(run_id) if chain else browser.scan(run_id)

    @router.get("/{run_id}/outputs/{identity}/file")
    def file(run_id: str, identity: str, download: bool = False) -> FileResponse:
        with output_errors():
            return browser.file(run_id, identity, download)

    @router.post("/{run_id}/outputs/{identity}/comfyui")
    def comfyui(run_id: str, identity: str) -> dict[str, Any]:
        with output_errors():
            return browser.comfyui(run_id, identity)

    @router.get("/{run_id}/outputs/{identity}/comfyui")
    def comfyui_file(run_id: str, identity: str) -> FileResponse:
        with output_errors():
            return browser.comfyui_file(run_id, identity)

    @router.get("/{run_id}/compare/{other_id}")
    def compare(run_id: str, other_id: str) -> dict[str, Any]:
        with output_errors():
            return compare_runs(service.get(run_id), service.get(other_id))

    return router
