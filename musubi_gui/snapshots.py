"""Copy effective dataset inputs and fingerprint preparation dependencies."""

import hashlib
import json
import shutil
import subprocess  # nosec B404
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from threading import Event
from typing import Any

from musubi_gui.diagnostics import training_environment, upstream_revision
from musubi_gui.job_models import Job
from musubi_gui.job_review import review_job
from musubi_gui.job_stages import build_stages, effective_settings
from musubi_gui.job_store import JobStore, load_job
from musubi_gui.run_paths import RunPaths, create_run_directory
from musubi_gui.safetensors_file import safetensors_header
from musubi_gui.settings import Settings, atomic_json, training_settings, within_root
from musubi_gui.training_sections import dataset_toml, layout_identity, plan_sections, section_folders
from musubi_gui.video_sampling import WAN_FPS, source_rates

# Left in an incomplete Run folder, saying the snapshot failed and the folder can be removed after inspection.
SNAPSHOT_ERROR = "snapshot-error.json"


def digest_file(path: Path, *, cancelled: Event | None = None) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b""):
            if cancelled is not None and cancelled.is_set():
                raise InterruptedError("File inspection cancelled during service shutdown.")
            hasher.update(chunk)
    return hasher.hexdigest()


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def model_identity(path: str | Path) -> dict[str, Any]:
    """A component file's size, time and header, or the same for every file in a model folder."""
    file = Path(path)
    if file.is_dir():
        files = sorted(child for child in file.rglob("*") if child.is_file())
        return {
            "path": str(file.resolve()),
            "files": {child.relative_to(file).as_posix(): model_identity(child) | {"path": None} for child in files},
        }
    stat = file.stat()
    return {
        "path": str(file.resolve()),
        "bytes": stat.st_size,
        "modified_ns": stat.st_mtime_ns,
        "header_sha256": digest(safetensors_header(file)) if file.suffix == ".safetensors" else None,
    }


def component_identity(key: str, path: str) -> dict[str, Any]:
    identity = model_identity(path)
    if key == "flux2_text":
        from musubi_gui.flux2 import text_shards
        from musubi_gui.flux2_processor import REVISION

        identity["processor"] = REVISION
        identity["shards"] = [model_identity(shard) for shard in text_shards(Path(path))[1:]]
    return identity


def checkout_identity(checkout: Path) -> dict[str, str]:
    git = shutil.which("git")
    if not git:
        raise ValueError("Git is required to validate the prepared training source.")
    # B603: fixed read-only source enumeration; no shell or user command arguments.
    result = subprocess.run(
        [git, "-C", str(checkout), "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )  # nosec B603
    files = {}
    for name in result.stdout.split("\0"):
        if name and (name.endswith(".py") or name in {"pyproject.toml", "uv.lock"}):
            path = within_root(checkout / name, [checkout])
            if not path.is_file():
                raise ValueError("Training source disappeared during preparation. Retry after the checkout is stable.")
            files[name] = digest_file(path)
    return {"revision": upstream_revision(checkout), "source_digest": digest(files)}


def cache_environment_identity(settings: Settings, environment: dict[str, Any]) -> dict[str, Any]:
    """Only stable producer identities belong in reusable-cache keys."""
    executable = Path(settings.python).resolve()
    stat = executable.stat()
    return {
        "executable": {"path": str(executable), "bytes": stat.st_size, "modified_ns": stat.st_mtime_ns},
        "python": environment.get("python"),
        "platform": environment.get("platform"),
        "packages": environment.get("packages", {}),
        "preprocessing_packages": environment.get("preprocessing_packages", {}),
        "cuda": environment.get("cuda"),
    }


def job_manifest(store: Any, job: Job) -> dict[str, Any]:
    """Every listed dataset's manifest in one, keeping the keys a single-dataset manifest always had.

    Each item names its dataset, because relative paths can repeat across datasets.
    """
    parts = [(entry, store.manifest(entry.dataset_id)) for entry in job.datasets]
    manifest: dict[str, Any] = (
        {**parts[0][1]}
        if len(parts) == 1
        else {
            "dataset": parts[0][1]["dataset"],
            "excluded": [item for _, part in parts for item in part["excluded"]],
            "invalid": [item for _, part in parts for item in part["invalid"]],
            "digest": digest([part["digest"] for _, part in parts]),
        }
    )
    manifest["items"] = [{**item, "dataset_id": entry.dataset_id} for entry, part in parts for item in part["items"]]
    manifest["datasets"] = [
        {"dataset_id": entry.dataset_id, "repeats": entry.repeats, "name": part["dataset"]["name"]}
        for entry, part in parts
    ]
    return manifest


def cache_stage_keys(
    job: Job, items: list[dict[str, Any]], models: dict[str, Any], checkout: dict[str, str], environment: dict[str, Any]
) -> tuple[dict[str, str], list[dict[str, Any]], list[dict[str, Any]]]:
    """The reusable-cache keys, with the media and caption identities they cover."""
    preparation_settings = job.config.model_dump(
        include={
            "width",
            "height",
            "frames",
            "batch_size",
            "repeats",
            "enable_bucket",
            "bucket_no_upscale",
            "recipe",
            "audio_policy",
        }
    )
    if job.family == "wan":
        # Sections resample each source rate to 16 fps; caches built from un-resampled TOML are never reused.
        config = job.config
        preparation_settings["video_sampling"] = {
            "target_fps": WAN_FPS,
            "source_fps": source_rates(items),
            "frame_extraction": config.frame_extraction,
            "frame_stride": config.frame_stride if config.frame_extraction == "slide" else None,
            "frame_sample": config.frame_sample if config.frame_extraction == "uniform" else None,
        }
    media = [
        {"path": item["path"], "sha256": item["sha256"], "audio": item.get("audio") if job.family == "h3" else None}
        for item in items
    ]
    captions = [
        {"path": item["path"], "text": item["caption"]["text"], "exists": item["caption"]["exists"]} for item in items
    ]
    # One dataset's keys stay as they were, so its caches stay reusable.
    layout = {"sections": layout_identity(job, items)} if len(job.datasets) > 1 else {}
    if any(entry.resolution is not None for entry in job.datasets):
        layout = {"sections": layout_identity(job, items)}
    keys = {
        "latent_cache": digest(
            {
                "media": media,
                "settings": preparation_settings,
                "models": {k: v for k, v in models.items() if "vae" in k},
                "checkout": checkout,
                "environment": environment,
                **layout,
            }
        ),
        "text_cache": digest(
            {
                "captions": captions,
                "settings": preparation_settings,
                "models": {k: v for k, v in models.items() if k.endswith(("_t5", "_text"))},
                "checkout": checkout,
                "environment": environment,
                **layout,
            }
        ),
    }
    return keys, media, captions


@dataclass
class SnapshotIdentity:
    root: Path
    job: Job
    settings: Settings
    manifest: dict[str, Any]
    provenance: dict[str, Any]
    stage_keys: dict[str, str]
    fingerprint: str

    def matches_run(self, run: dict[str, Any]) -> bool:
        if not run.get("segment"):
            # A retry appends its execution ID to the original input fingerprint on each attempt.
            fingerprint: str = run["fingerprint"]
            return self.fingerprint == fingerprint.partition(":retry:")[0]
        # Restored segments get their own execution fingerprint. Their frozen cache keys still identify
        # media, captions and cache producers; the saved settings and models identify the other inputs.
        return (
            self.job.revision == run["job"]["revision"]
            and self.stage_keys == run.get("stage_keys")
            and self.provenance["models"] == run.get("provenance", {}).get("models")
            and self.settings.model_dump() == run["settings"]
        )


def identify_snapshot(
    root: Path, job_id: str, *, fixture_mode: bool = False, reviewed_revision: int | None = None
) -> SnapshotIdentity:
    job = load_job(root, job_id)
    if reviewed_revision is not None and job.revision != reviewed_revision:
        raise ValueError(
            f"The job changed from revision {reviewed_revision} to revision {job.revision}. "
            "Choose Review configuration to load and review the latest revision."
        )
    if JobStore(root).is_archived(job_id):
        raise ValueError("This job is archived. Restore it from Jobs before preparing a new Run.")
    return identify_job(root, job, fixture_mode=fixture_mode)


def identify_job(root: Path, job: Job, *, fixture_mode: bool = False) -> SnapshotIdentity:
    """The inputs a snapshot of `job` would freeze, after review confirms it can be prepared."""
    settings = effective_settings(job, training_settings(root, fixture_mode=fixture_mode))
    review = review_job(root, job, settings, fixture_mode=fixture_mode)
    return reviewed_identity(root, job, settings, review, fixture_mode=fixture_mode)


def reviewed_identity(
    root: Path, job: Job, settings: Settings, review: dict[str, Any], *, fixture_mode: bool
) -> SnapshotIdentity:
    """Identify the exact inputs of an existing review without repeating validation."""
    if not review["valid"]:
        raise ValueError("Preparation blocked: " + " ".join(review["errors"]))
    store: Any = import_module("musubi_gui.datasets").DatasetStore(root)
    manifest = job_manifest(store, job)
    if not manifest["items"]:
        raise ValueError("No effective dataset items remain.")
    models = {
        key: component_identity(key, value)
        for key, value in settings.models.items()
        if key.startswith(job.family + "_") and value
    }
    environment = training_environment(settings)
    if fixture_mode:
        environment["synthetic_fixture"] = True
    provenance = {
        "upstream_revision": review["upstream_revision"],
        "models": models,
        "environment": environment,
        "checkout": checkout_identity(Path(settings.checkout)),
        "cache_environment": cache_environment_identity(settings, environment),
        "audio_coverage": review.get("audio_coverage", {}),
    }
    keys, media, captions = cache_stage_keys(
        job, manifest["items"], models, provenance["checkout"], provenance["cache_environment"]
    )
    stable_provenance: dict[str, Any] = {**provenance}
    stable_provenance["environment"] = provenance["cache_environment"]
    identity = digest(
        {
            "job": job.model_dump(),
            "settings": settings.model_dump(),
            "media": media,
            "captions": captions,
            "provenance": stable_provenance,
        }
    )
    return SnapshotIdentity(root, job, settings, manifest, provenance, keys, identity)


def materialize_snapshot(
    inputs: SnapshotIdentity, *, directory: Path | None = None, cache: Path | None = None
) -> dict[str, Any]:
    """Copy the inputs into a new Run folder, or into `directory` and `cache` that a resumed segment created."""
    job, settings, manifest = inputs.job, inputs.settings, inputs.manifest
    provenance, keys, identity = inputs.provenance, inputs.stage_keys, inputs.fingerprint
    store: Any = import_module("musubi_gui.datasets").DatasetStore(inputs.root)
    if directory is None:
        output_runs = within_root(Path(settings.output_root) / "runs", [Path(settings.output_root)])
        directory = create_run_directory(output_runs, job.name)
    if cache is None:
        cache_runs = within_root(Path(settings.cache_root) / "runs", [Path(settings.cache_root)])
        cache = create_run_directory(cache_runs, job.name)
    snapshot_record: dict[str, Any] = {
        "version": 1,
        "status": "materializing",
        "fingerprint": identity,
        "job": job.model_dump(),
        "settings": settings.model_dump(),
        "manifest": manifest,
        "provenance": provenance,
        "cache": str(cache),
        "notice": "A snapshot without a published Run is incomplete; source files are preserved.",
    }
    config = RunPaths(directory).config
    config.mkdir()
    atomic_json(config / "snapshot.json", snapshot_record)
    files: dict[str, str] = {}
    try:
        atomic_json(config / "provenance.json", provenance)
        media_directory = directory / "media"
        media_directory.mkdir()
        sections = plan_sections(job, manifest["items"], directory, cache)
        folders = section_folders(sections)
        for index, item in enumerate(manifest["items"]):
            source = store.media_path(item["dataset_id"], item["id"])
            folder = folders.get(item["id"])
            if folder is None:
                raise ValueError(f"{item['name']}: its frame rate is unknown; rescan the dataset before preparation.")
            folder.mkdir(parents=True, exist_ok=True)
            target = folder / f"item{index:06d}{source.suffix.lower()}"
            shutil.copyfile(source, target)
            actual = digest_file(target)
            if actual != item["sha256"]:
                raise ValueError(f"{item['name']} changed during snapshot creation; rescan and retry.")
            item["snapshot_path"] = str(target)
            files[str(target)] = actual
            caption = target.with_suffix(".txt")
            caption.write_text(item["caption"]["text"], encoding="utf-8")
            files[str(caption)] = digest_file(caption)
            audio = item.get("audio") if job.family == "h3" else None
            if audio and audio.get("source") in {"explicit", "sidecar"}:
                source_audio = Path(audio["audio_path"])
                audio_directory = media_directory / "audio"
                audio_directory.mkdir(exist_ok=True)
                target_audio = audio_directory / (target.stem + source_audio.suffix.lower())
                shutil.copyfile(source_audio, target_audio)
                actual_audio = digest_file(target_audio)
                if actual_audio != audio["audio_sha256"]:
                    raise ValueError(f"{item['name']}: audio changed while freezing the dataset. Rescan and retry.")
                audio["snapshot_path"] = str(target_audio)
                files[str(target_audio)] = actual_audio
        native = config / "dataset.toml"
        native_text = dataset_toml(job, sections)
        for section in sections:
            if section.jsonl:
                records = []
                for item in section.items:
                    record = {"video_path": item["snapshot_path"], "caption": item["caption"]["text"]}
                    audio = item.get("audio")
                    if audio and audio.get("source") in {"explicit", "sidecar"}:
                        record["audio_path"] = audio["snapshot_path"]
                    records.append(record)
                section.jsonl.write_text(
                    "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n", encoding="utf-8"
                )
                files[str(section.jsonl)] = digest_file(section.jsonl)
        native.write_text(native_text, encoding="utf-8")
        files[str(native)] = digest_file(native)
        if job.config.preview_every:
            from musubi_gui.preview import preview_prompt

            prompts = config / "previews.json"
            atomic_json(prompts, preview_prompt(job))
            files[str(prompts)] = digest_file(prompts)
        snapshot_record.update(status="materialized", input_files=files)
        atomic_json(config / "snapshot.json", snapshot_record)
        return {
            "job": job.model_dump(),
            "settings": settings,
            "manifest": manifest,
            "directory": directory,
            "cache": cache,
            "stages": build_stages(job, settings, directory, cache, {item["kind"] for item in manifest["items"]}),
            "fingerprint": identity,
            "stage_keys": keys,
            "input_files": files,
            "provenance": provenance,
        }
    except BaseException:
        snapshot_record.update(status="incomplete")
        atomic_json(config / "snapshot.json", snapshot_record)
        atomic_json(
            config / SNAPSHOT_ERROR,
            {
                "status": "incomplete",
                "message": "Snapshot creation failed; sources were preserved. Remove this incomplete run directory after inspecting it.",
            },
        )
        raise


def snapshot_plan(root: Path, job_id: str, *, fixture_mode: bool = False) -> dict[str, Any]:
    return materialize_snapshot(identify_snapshot(root, job_id, fixture_mode=fixture_mode))


def verify_inputs(run: dict[str, Any]) -> None:
    config = run.get("job", {}).get("config", {})
    if "optimizer" in config:
        for stage in run.get("stages", []):
            if stage["name"] != "train":
                continue
            args = stage["args"]
            if "--optimizer_type" not in args or args[
                args.index("--optimizer_type") + 1 : args.index("--optimizer_type") + 2
            ] != [config["optimizer"]]:
                raise ValueError(
                    "Optimizer differs from the frozen training configuration; incompatible restoration is blocked."
                )
    if "timestep_sampling" in config:
        parameters = [("--timestep_sampling", config["timestep_sampling"])]
        tunable = run["job"]["family"] in {"wan", "qwen21"}
        if tunable and config["timestep_sampling"] in {"shift", "sigmoid", "qwen_shift"}:
            parameters.append(("--sigmoid_scale", str(config.get("sigmoid_scale", 1.0))))
        if tunable and config["timestep_sampling"] == "shift":
            parameters.append(("--discrete_flow_shift", str(config.get("discrete_flow_shift", 3.0))))
        for stage in run.get("stages", []):
            if stage["name"] == "train":
                args = stage["args"]
                # H3's pinned parser owns its uniform default; keep existing H3 command arrays unchanged.
                if (
                    run["job"]["family"] == "h3"
                    and "--timestep_sampling" not in args
                    and config["timestep_sampling"] == "uniform"
                ):
                    continue
                if any(
                    flag not in args or args[args.index(flag) + 1 : args.index(flag) + 2] != [value]
                    for flag, value in parameters
                ):
                    raise ValueError(
                        "Timestep strategy differs from the frozen training configuration; incompatible restoration is blocked."
                    )
    for path, expected in run.get("input_files", {}).items():
        if not Path(path).is_file() or digest_file(Path(path)) != expected:
            raise ValueError(
                "Frozen dataset inputs changed or disappeared. Create a new preparation; the original run is retained."
            )
    for key, identity in run.get("provenance", {}).get("models", {}).items():
        if component_identity(key, identity["path"]) != identity:
            raise ValueError("A model component changed after preparation. Prepare a new revision.")
    previous = run.get("provenance", {}).get("checkout")
    if previous and checkout_identity(Path(run["settings"]["checkout"])) != previous:
        raise ValueError(
            "The training checkout changed after preparation. Prepare a new revision to record its actual code."
        )
    expected_runtime = run.get("provenance", {}).get("cache_environment")
    if expected_runtime:
        settings = Settings.model_validate(run["settings"])
        current_runtime = cache_environment_identity(settings, training_environment(settings, versions_only=True))
        for key in ["executable", "python", "platform", "packages", "preprocessing_packages"]:
            # Earlier records did not record optional preprocessors. Preserve their readability.
            if key in expected_runtime and current_runtime[key] != expected_runtime[key]:
                raise ValueError(
                    "The selected training environment changed after preparation. Prepare a new revision to record its actual package versions."
                )
