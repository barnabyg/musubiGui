"""ComfyUI copies of Qwen-Image 2.1 LoRAs, converted to Diffusers keys by the pinned upstream script.

ComfyUI fuses img_mlp.gate_layer and img_mlp.proj into gate_up and skips those modules of a LoRA
saved with Musubi's lora_unet_* keys. Copies live in their own folder, so checkpoint retention,
deduplication and resume, which read the Run folder's top level and its state folder, never see them.
"""

import os
import subprocess  # nosec B404
from pathlib import Path

from musubi_gui.settings import Settings

FOLDER = "comfyui"
FAMILIES = {"qwen21"}


def comfyui_path(directory: Path, checkpoint: Path) -> Path:
    return directory / FOLDER / f"{checkpoint.stem}-comfyui.safetensors"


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
