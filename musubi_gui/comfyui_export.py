"""ComfyUI copies of Qwen-Image 2.1 LoRAs, converted to Diffusers keys by the pinned upstream script.

ComfyUI fuses img_mlp.gate_layer and img_mlp.proj into gate_up and skips those modules of a LoRA
saved with Musubi's lora_unet_* keys. Copies live in their own folder, so checkpoint retention,
deduplication and resume, which read the Run folder's top level and its state folder, never see them.
A Run's copies are made automatically when its training ends, and on request for any LoRA still
without a current copy.
"""

import os
import subprocess  # nosec B404
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from musubi_gui.redaction import redact
from musubi_gui.run_paths import RunPaths
from musubi_gui.run_store import RunStore
from musubi_gui.settings import Settings

FOLDER = "comfyui"
FAMILIES = {"qwen21"}
# Converting a LoRA takes seconds to minutes; one conversion at a time, whoever asked for it.
conversion_lock = threading.Lock()


def comfyui_path(directory: Path, checkpoint: Path) -> Path:
    return directory / FOLDER / f"{checkpoint.stem}-comfyui.safetensors"


def is_current(source: Path, destination: Path) -> bool:
    """Whether the copy was written after the LoRA's latest write."""
    try:
        return destination.stat().st_mtime_ns >= source.stat().st_mtime_ns
    except FileNotFoundError:
        return False


def convert(settings: Settings, source: Path, destination: Path) -> None:
    """Write the converted copy atomically; the original LoRA is never changed."""
    # The script runs from the checkout, so relative paths would resolve against it.
    source, destination = source.resolve(), destination.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    pending = destination.with_name(f".pending-{destination.name}")
    pending.unlink(missing_ok=True)
    try:
        # B603: fixed upstream script through the selected training Python; no shell.
        result = subprocess.run(
            [
                settings.python,
                "-X",
                "utf8",
                "-B",
                str(Path(settings.checkout) / "convert_lora.py"),
                "--input",
                str(source),
                "--output",
                str(pending),
                "--target",
                "other",
                "--diffusers_prefix",
                "transformer",
            ],
            cwd=settings.checkout,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=900,
        )  # nosec B603
        if result.returncode or not pending.is_file():
            tail = (result.stderr or result.stdout).strip().splitlines()[-1:] or ["no output"]
            raise ValueError(f"ComfyUI conversion failed: {tail[0]}")
        os.replace(pending, destination)
    except subprocess.TimeoutExpired as error:
        raise ValueError("ComfyUI conversion did not finish within 15 minutes.") from error
    finally:
        pending.unlink(missing_ok=True)


class ComfyUIScheduler:
    """Converts each LoRA of a Qwen-Image 2.1 Run on a background thread once its training ends.

    Requests coalesce per Run. Retention is applied first, so LoRAs it is about to remove aren't
    converted. The Run records `comfyui_state`: `converting` from the request, then `done` or
    `failed` with `comfyui_error`; a failed LoRA can still be converted on request. A restart
    resumes the Runs left converting.
    """

    def __init__(
        self,
        store: RunStore,
        stopping: threading.Event,
        settings: Callable[[], Settings],
        retain: Callable[[str], None],
    ):
        self.store = store
        self.stopping = stopping
        self.settings = settings
        self.retain = retain
        self.condition = threading.Condition()
        self.requested: set[str] = set()
        self.thread = threading.Thread(target=self._convert_requested, name="musubi-comfyui", daemon=True)

    def start(self) -> None:
        for run in self.store.list():
            if run.get("comfyui_state") == "converting":
                self.requested.add(run["id"])
        self.thread.start()

    def request(self, run_id: str) -> None:
        """Queue the Run's conversion; never raises, since training's own outcome comes first."""
        try:
            if self.store.get(run_id)["job"]["family"] not in FAMILIES:
                return
            self.store.update(run_id, lambda record: record.update(comfyui_state="converting"))
        except (OSError, ValueError):
            return
        with self.condition:
            self.requested.add(run_id)
            self.condition.notify()

    def wake(self) -> None:
        with self.condition:
            self.condition.notify_all()

    def join(self) -> None:
        # A conversion already running is left to finish; the thread is a daemon.
        if self.thread.is_alive():
            self.thread.join(timeout=5)

    def _convert_requested(self) -> None:
        while not self.stopping.is_set():
            with self.condition:
                self.condition.wait_for(lambda: self.requested or self.stopping.is_set())
                if self.stopping.is_set():
                    return
                run_id = self.requested.pop()
            try:
                self.convert_run(run_id)
            except (OSError, ValueError):
                # A Run may have been deleted after its request was queued.
                continue

    def convert_run(self, run_id: str) -> None:
        run = self.store.get(run_id)
        if run["job"]["family"] not in FAMILIES or run["status"] == "deleting":
            return
        try:
            self.retain(run_id)
        except (OSError, ValueError):
            pass  # Retention reports its own failure on the Run; convert what is there.
        directory = RunPaths.from_record(run).directory
        failures: list[str] = []
        for source in sorted(directory.glob("*.safetensors")):
            if self.stopping.is_set():
                return
            destination = comfyui_path(directory, source)
            with conversion_lock:
                if is_current(source, destination) or not source.is_file():
                    continue
                try:
                    convert(self.settings(), source, destination)
                except (OSError, ValueError) as error:
                    if source.is_file():
                        failures.append(f"{source.name}: {redact(str(error))}")
                    continue
                if self.store.get(run_id)["status"] == "deleting":
                    destination.unlink(missing_ok=True)
                    return

        def record(entry: dict[str, Any]) -> None:
            entry["comfyui_state"] = "failed" if failures else "done"
            if failures:
                entry["comfyui_error"] = "; ".join(failures)
            else:
                entry.pop("comfyui_error", None)

        self.store.update(run_id, record)
