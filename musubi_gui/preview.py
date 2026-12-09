"""Frozen native trainer prompts; sampling runs inside the existing training process."""

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from musubi_gui.media_probe import inspect
from musubi_gui.run_paths import RunPaths
from musubi_gui.sampling import native_preview_frames, sample_geometry
from musubi_gui.settings import Settings
from musubi_gui.step_offset import due_steps

if TYPE_CHECKING:
    from musubi_gui.job_models import Job


def preview_prompt(job: "Job") -> list[dict[str, Any]]:
    config = job.config
    width, height, _ = sample_geometry(config)
    frames = native_preview_frames(job.family, config)
    return [
        {
            "prompt": config.sample_prompt,
            "seed": config.seed,
            "width": width,
            "height": height,
            "frame_count": frames,
            "sample_steps": config.sample_steps,
            **({"guidance_scale": config.sample_guidance} if job.family == "flux2" else {}),
        }
    ]


def preview_arguments(job: "Job", settings: Settings, run: Path) -> list[str]:
    args = [
        "--sample_every_n_steps",
        str(job.config.preview_every),
        "--sample_prompts",
        str(RunPaths(run).config / "previews.json"),
    ]
    if job.family == "wan":
        args.extend(
            ["--t5", settings.models["wan_t5"], "--fp8_t5", "--vae", settings.models["wan_vae"], "--vae_cache_cpu"]
        )
    elif job.family == "flux2":
        # The training recipe already supplies the autoencoder and Mistral weights.
        return args
    elif job.family == "qwen21":
        args.extend(
            ["--text_encoder", settings.models["qwen21_text"], "--fp8_vl", "--vae", settings.models["qwen21_vae"]]
        )
    else:
        args.extend(
            [
                "--text_encoder",
                settings.models["h3_text"],
                "--text_encoder_blocks_to_swap",
                "50",
                "--video_vae",
                settings.models["h3_video_vae"],
                "--audio_vae",
                settings.models["h3_audio_vae"],
            ]
        )
    return args


def preview_step(file: Path) -> int | None:
    # save_images_grid appends a three-digit frame index to one-frame PNG samples.
    match = re.search(r"_(\d{6,})_\d{2}_\d{14}(?:_-?\d+)?(?:_\d{3})?$", file.stem)
    return int(match[1]) if match else None


def validate_previews(args: list[str], family: str, step_offset: int = 0, *, directory: Path) -> None:
    """A trainer's success exit alone does not establish that requested previews exist.

    A restored segment names previews by global step, at interval multiples after `step_offset`.
    """
    if "--sample_every_n_steps" not in args:
        return
    interval = int(args[args.index("--sample_every_n_steps") + 1])
    steps = int(args[args.index("--max_train_steps") + 1])
    found = {preview_step(file): file for file in directory.glob("*") if file.suffix.lower() in {".mp4", ".png"}}
    for step in due_steps(interval, step_offset, steps):
        if step not in found:
            raise ValueError(f"Training exited successfully but the preview at step {step} is missing.")
        metadata = inspect(found[step])
        if family == "h3" and (not metadata.get("frames") or not metadata.get("audio")):
            raise ValueError(f"H3 preview at step {step} needs decodable video and audio.")
