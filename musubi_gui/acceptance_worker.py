"""Deterministic CPU subprocesses used only by explicitly selected acceptance fixtures."""

import argparse
import json
import os
import time
import tomllib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from musubi_gui.checkpoint_names import expert_step_name
from musubi_gui.resume_learning_rate import LearningRateOverride
from musubi_gui.run_paths import RunPaths
from musubi_gui.step_offset import ENVIRONMENT, StepSchedule
from musubi_gui.trainer_control import ENVIRONMENT as CONTROL_ENVIRONMENT
from musubi_gui.trainer_control import TrainerControl, post_optimizer_step
from musubi_gui.training_timing import TrainingTiming

# In the synthetic checkout, lets checks that never act while a stage runs skip the paced steps.
INSTANT_STEPS = "instant-steps"


def tensor(file: Path, **metadata: str) -> None:
    """Write a tiny, labelled tensor container; it is never a usable model."""
    header = json.dumps(
        {
            "__metadata__": {"purpose": "SYNTHETIC ACCEPTANCE FIXTURE, NOT A TRAINED MODEL", **metadata},
            "fixture.weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
        }
    ).encode("utf-8")
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(len(header).to_bytes(8, "little") + header + bytes(4))


def convert_lora() -> None:
    """Stands in for upstream convert_lora.py: a labelled copy that records its source and target format."""
    parser = argparse.ArgumentParser(description=convert_lora.__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target", choices=["other", "default"], required=True)
    parser.add_argument("--diffusers_prefix", default="diffusion_model")
    args = parser.parse_args()
    if not args.input.is_file():
        print(f"Input LoRA not found: {args.input}", flush=True)
        raise SystemExit(2)
    tensor(args.output, converted_from=args.input.name, target=args.target, prefix=args.diffusers_prefix)
    print("SYNTHETIC LoRA conversion complete", flush=True)


def main(stage: str | None = None, *, architecture: str | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    if stage is None:
        parser.add_argument("stage", choices=["latent_cache", "text_cache", "train", "generate"])
    parser.add_argument("--dataset_config", type=Path)
    parser.add_argument("--task", default="t2v-A14B")
    parser.add_argument("--uncond_output", type=Path)
    parser.add_argument("--one_frame", action="store_true")
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--output_dir", type=Path)
    parser.add_argument("--output_name", default="fixture")
    parser.add_argument("--max_train_steps", type=int, default=2)
    parser.add_argument("--save_every_n_steps", type=int)
    parser.add_argument("--sample_every_n_steps", type=int)
    parser.add_argument("--sample_prompts", type=Path)
    parser.add_argument("--save_state", action="store_true")
    parser.add_argument("--save_state_on_train_end", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--learning_rate", type=float)
    parser.add_argument("--save_path", type=Path)
    parser.add_argument("--video_size", nargs=2, type=int, default=[256, 256])
    parser.add_argument("--video_length", type=int, default=17)
    parser.add_argument("--image_size", nargs=2, type=int)
    parser.add_argument("--output_type", default="video")
    args, _ = parser.parse_known_args()
    stage = stage or str(args.stage)
    marker = Path.cwd() / ".musubi-gui-fixture.json"
    try:
        valid = json.loads(marker.read_text(encoding="utf-8")) == {"version": 1, "kind": "synthetic-worker"}
    except (OSError, ValueError):
        valid = False
    if not valid:
        print("Refusing to run without the explicit synthetic checkout marker.")
        raise SystemExit(2)
    print(f"SYNTHETIC ACCEPTANCE FIXTURE: {stage}; no GPU or model is used.", flush=True)
    if (Path.cwd() / f"fail-{stage}").exists():
        print("Deliberate fixture failure: remove the named fail marker and retry.", flush=True)
        raise SystemExit(3)
    if stage in {"latent_cache", "text_cache"}:
        if args.dataset_config is None:
            parser.error("--dataset_config is required for cache fixtures")
        data: dict[str, Any] = tomllib.loads(args.dataset_config.read_text(encoding="utf-8"))
        architecture = architecture or ("mmh3" if args.task == "t2va" else "wan")
        written, skipped = 0, 0
        for dataset in data.get("datasets", []):
            if args.task == "t2va" and "image_directory" in dataset and not args.one_frame:
                # As upstream's cache plan does, so the fixture catches a job missing the flag.
                print("MiniMax-H3 image datasets require --one_frame (experimental one-frame training)", flush=True)
                raise SystemExit(2)
            media_root = Path(dataset.get("video_directory", dataset.get("image_directory", "")))
            media_files = (
                [
                    Path(json.loads(line)["video_path"])
                    for line in Path(dataset["video_jsonl_file"]).read_text(encoding="utf-8").splitlines()
                ]
                if "video_jsonl_file" in dataset
                else list(media_root.iterdir())
            )
            # Like the real loaders, each section processes only its own media kind,
            # even when its image/video directories point at the same mixed folder.
            suffixes = (
                {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".avif"}
                if "image_directory" in dataset
                else {".mp4", ".mov", ".mkv", ".webm", ".avi"}
            )
            for media in media_files:
                if media.suffix.lower() not in suffixes:
                    continue
                suffix = f"0256x0256_{architecture}" if stage == "latent_cache" else f"{architecture}_te"
                file = Path(dataset["cache_directory"]) / f"{media.stem}_{suffix}.safetensors"
                # As upstream's --skip_existing does, an item whose cache file exists isn't cached again.
                if args.skip_existing and file.is_file():
                    skipped += 1
                    continue
                tensor(file)
                written += 1
        print(f"SYNTHETIC {stage}: cached {written} items, skipped {skipped} existing", flush=True)
        if args.uncond_output:
            tensor(args.uncond_output)
        if stage == "latent_cache":
            print("supervised_audio_fraction=1.000000 (synthetic orchestration fixture)", flush=True)
    elif stage == "train":
        if args.output_dir is None:
            parser.error("--output_dir is required for training fixtures")
        if Path(args.output_name).name != args.output_name or args.output_name in {"", ".", ".."}:
            parser.error("--output_name must be a simple filename")
        previous = 0
        # A stand-in optimizer with one param group, built from the arguments as upstream's is.
        optimizer = SimpleNamespace(param_groups=[{"lr": args.learning_rate, "initial_lr": args.learning_rate}])
        override = LearningRateOverride()
        if args.learning_rate is not None:
            override.capture(optimizer, None)
        if args.resume:
            saved = json.loads((args.resume / "trainer_state.json").read_text(encoding="utf-8"))
            if not saved.get("synthetic"):
                parser.error("fixture resumes accept only synthetic saved state")
            previous = int(saved["optimizer_step"])
            # As loading the state does; states saved before the fixture recorded a rate keep the configured one.
            restored = saved.get("learning_rate", args.learning_rate)
            optimizer.param_groups = [{"lr": restored, "initial_lr": restored}]
        # As the app's trainer entry point does at on_train_start, after the state loads.
        if line := override.apply(resuming=bool(args.resume), learning_rate=args.learning_rate, optimizer=optimizer):
            print(line, flush=True)

        def save_state(state: Path, step: int) -> None:
            state.mkdir(parents=True, exist_ok=True)
            (state / "trainer_state.json").write_text(
                json.dumps(
                    {
                        "version": 1,
                        "synthetic": True,
                        "global_step": step,
                        "optimizer_step": previous + step,
                        "segment_steps": step,
                        **(
                            {"learning_rate": optimizer.param_groups[0]["lr"]}
                            if optimizer.param_groups[0]["lr"] is not None
                            else {}
                        ),
                    }
                ),
                encoding="utf-8",
            )
            tensor(state / "model.safetensors")
            tensor(state / "optimizer.bin")
            tensor(state / "random_states_0.pkl")
            (state / "scheduler.bin").write_text("synthetic scheduler", encoding="utf-8")

        # Longer runs stay slow enough to be observed and stopped; the two-step default needn't wait.
        step_seconds = 0.5 if args.max_train_steps > 2 and not (Path.cwd() / INSTANT_STEPS).exists() else 0
        timing = (
            TrainingTiming(Path(os.environ["MUSUBI_RUN_TIMING_FILE"]))
            if os.environ.get("MUSUBI_RUN_TIMING_FILE")
            else None
        )
        paths = RunPaths(args.output_dir)
        expert_offset = os.environ.get("MUSUBI_EXPERT_STEP_OFFSET")
        # As the app's trainer entry point does: a restored segment names saves and previews by global step,
        # at interval multiples after the offset, while its progress bar counts this segment's updates.
        step_offset = int(os.environ.get(ENVIRONMENT) or 0) if expert_offset is None else 0
        schedule = StepSchedule(step_offset)
        request = os.environ.get(CONTROL_ENVIRONMENT)
        control = TrainerControl(Path(request)) if request else None
        for step in range(1, args.max_train_steps + 1):
            if control:
                # The next batch after a Save and stop step ends the process cleanly.
                control.after_save()
            time.sleep(step_seconds)
            current = step_offset + step
            if timing:
                timing.step(current)
            print(
                f"steps: {step}/{args.max_train_steps} loss=0.0 (synthetic optimizer_step={previous + step})",
                flush=True,
            )
            # The app's trainer hook: this step's intervals, and any control request.
            post_optimizer_step(
                args,
                step,
                schedule,
                expert_step_offset=int(expert_offset) if expert_offset is not None else None,
                control=control,
            )
            if args.sample_every_n_steps and step % args.sample_every_n_steps == 0:
                if timing:
                    timing.preview_start(current)
                if args.sample_prompts is None:
                    parser.error("--sample_prompts is required for previews")
                prompt = json.loads(args.sample_prompts.read_text(encoding="utf-8"))[0]
                stem = f"{args.output_name}_{current:06d}_00_20261110000000_{prompt['seed']}"
                destination = paths.previews / (f"{stem}_000.png" if prompt["frame_count"] == 1 else f"{stem}.mp4")
                destination.parent.mkdir(parents=True, exist_ok=True)
                if prompt["frame_count"] == 1:
                    from PIL import Image

                    Image.new("RGB", (prompt["width"], prompt["height"]), "red").save(destination)
                else:
                    from musubi_gui.acceptance import synthetic_video

                    synthetic_video(
                        destination,
                        prompt["frame_count"],
                        args.task == "t2va",
                        24,
                        width=prompt["width"],
                        height=prompt["height"],
                    )
                # The prompt shows which revision's previews.json a resumed segment read.
                print(f"SYNTHETIC preview complete at step {current}: {prompt.get('prompt', '')}", flush=True)
                if timing:
                    timing.preview_finish(completed=True)
            # Like upstream, interval saves stamp their own metadata and include the last step.
            if args.save_every_n_steps and step % args.save_every_n_steps == 0:
                name = (
                    expert_step_name(args.output_name, int(expert_offset), step)
                    if expert_offset is not None
                    else f"{args.output_name}-step{current:08d}"
                )
                tensor(args.output_dir / f"{name}.safetensors", saved=f"step {current}")
                if args.save_state:
                    save_state(paths.state / f"{name}-state", step)
        tensor(args.output_dir / f"{args.output_name}.safetensors", saved="train end")
        if args.save_state or args.save_state_on_train_end:
            save_state(paths.state / f"{args.output_name}-state", args.max_train_steps)
    elif stage == "generate":
        if args.save_path is None:
            parser.error("--save_path is required for sample fixtures")
        destination = args.save_path
        if args.output_type == "images":
            from PIL import Image

            destination.mkdir(parents=True, exist_ok=True)
            height, width = args.image_size or args.video_size
            Image.new("RGB", (width, height), "red").save(destination / "sample.png")
            print("SYNTHETIC image sample complete", flush=True)
            return
        if destination.suffix != ".mp4":
            destination /= "sample.mp4"
        destination.parent.mkdir(parents=True, exist_ok=True)
        from musubi_gui.acceptance import synthetic_video

        synthetic_video(
            destination,
            args.video_length,
            args.task == "t2va",
            24 if args.task == "t2va" else 16,
            width=args.video_size[1],
            height=args.video_size[0],
        )
    print(f"SYNTHETIC {stage} complete", flush=True)


if __name__ == "__main__":
    main()
