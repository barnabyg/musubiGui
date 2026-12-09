"""FLUX.2 dev text-to-image recipe for the pinned Musubi trainer."""

from pathlib import Path

from musubi_gui import flux2_processor
from musubi_gui.recipe import CAPTION, Stage, cli, python_args
from musubi_gui.safetensors_file import complete_safetensors
from musubi_gui.settings import Settings

FLUX2_MAX_BLOCKS_TO_SWAP = 29
TRAIN_SCRIPT = "flux_2_train_network.py"
FIRST_SHARD = "model-00001-of-00010.safetensors"


def text_shards(path: Path) -> list[Path]:
    """Return every expected sibling, including missing files for diagnostics."""
    if path.name != FIRST_SHARD:
        return []
    return [path.with_name(f"model-{i:05d}-of-00010.safetensors") for i in range(1, 11)]


def _check_weights(path: Path, component: str) -> None:
    if path.suffix != ".safetensors":
        raise ValueError("Choose a released FLUX.2 dev safetensors file.")
    header = complete_safetensors(path)
    tensors = {k: v for k, v in header.items() if k != "__metadata__"}
    if component == "flux2_vae":
        if tensors.get("bn.running_mean", {}).get("shape") != [128]:
            raise ValueError("Choose the original FLUX.2 ae.safetensors.")
        return
    if any(t["dtype"] != "BF16" for t in tensors.values()):
        raise ValueError("Choose the original BF16 weights. The recipe applies its own transformer scaling.")
    if component == "flux2_dit":
        if tensors.get("img_in.weight", {}).get("shape") != [6144, 128]:
            raise ValueError("Choose the original flux2-dev.safetensors transformer.")
    elif not any(key.startswith("language_model.") for key in tensors) or (
        path.name == FIRST_SHARD
        and tensors.get("language_model.model.embed_tokens.weight", {}).get("shape") != [131072, 5120]
    ):
        raise ValueError("Expected a FLUX.2 dev Mistral 3 text encoder shard.")


def validate_flux2(settings: Settings) -> list[str]:
    errors = []
    for component in ("flux2_dit", "flux2_vae", "flux2_text"):
        path = Path(settings.models.get(component, ""))
        files = text_shards(path) if component == "flux2_text" else [path]
        if not files:
            errors.append(f"{component}: choose {FIRST_SHARD} and keep all ten Mistral shards together.")
        for file in files:
            if not file.is_file():
                errors.append(f"{component}: missing {file.name or 'model file'}.")
                continue
            try:
                _check_weights(file, component)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                errors.append(f"{component}: {file.name}: {exc}")
    if not flux2_processor.available():
        errors.append(flux2_processor.MISSING)
    return errors


def flux2_stages(settings: Settings, run: Path, cache: Path) -> list[Stage]:
    model = settings.models
    version = ["--model_version", "dev"]
    dataset = ["--dataset_config", str(run / "dataset.toml")]
    vae = ["--vae", model["flux2_vae"]]
    text = ["--text_encoder", model["flux2_text"]]
    weights = ["--dit", model["flux2_dit"], *vae, *text]
    swap = ["--blocks_to_swap", str(FLUX2_MAX_BLOCKS_TO_SWAP)]
    batch = ["--batch_size", "1", "--num_workers", "1"]
    return [
        Stage(
            "fixture",
            [*python_args(settings), str(Path(__file__).with_name("fixture.py")), "flux2", str(run / "fixture")],
        ),
        Stage("latent_cache", cli(settings, "flux_2_cache_latents.py", *version, *dataset, *vae, *batch)),
        Stage(
            "text_cache",
            cli(settings, "flux_2_cache_text_encoder_outputs.py", *version, *dataset, *text, "--device", "cpu", *batch),
        ),
        Stage(
            "train",
            [
                *python_args(settings),
                "-m",
                "accelerate.commands.launch",
                "--num_processes",
                "1",
                "--num_machines",
                "1",
                "--mixed_precision",
                "bf16",
                "--dynamo_backend",
                "no",
                "--num_cpu_threads_per_process",
                "1",
                str(Path(settings.checkout) / TRAIN_SCRIPT),
                *version,
                *dataset,
                *weights,
                "--network_module",
                "networks.lora_flux_2",
                "--network_dim",
                "8",
                "--network_alpha",
                "8",
                "--sdpa",
                "--mixed_precision",
                "bf16",
                "--fp8_base",
                "--fp8_scaled",
                "--gradient_checkpointing",
                *swap,
                "--optimizer_type",
                "AdamW8bit",
                "--learning_rate",
                "1e-4",
                "--timestep_sampling",
                "flux2_shift",
                "--weighting_scheme",
                "none",
                "--max_train_steps",
                "2",
                "--save_every_n_steps",
                "1",
                "--max_data_loader_n_workers",
                "0",
                "--seed",
                "42",
                "--output_dir",
                str(run / "checkpoints"),
                "--output_name",
                "flux2-reference",
            ],
        ),
        Stage(
            "generate",
            [
                *python_args(settings),
                str(Path(__file__).with_name("flux2_generate.py")),
                str(Path(settings.checkout) / "flux_2_generate_image.py"),
                *version,
                *weights,
                "--fp8",
                "--fp8_scaled",
                *swap,
                "--attn_mode",
                "torch",
                "--image_size",
                "512",
                "512",
                "--infer_steps",
                "12",
                "--embedded_cfg_scale",
                "4.0",
                "--seed",
                "42",
                "--prompt",
                CAPTION,
                "--lora_weight",
                str(run / "checkpoints/flux2-reference.safetensors"),
                # The pinned merger expects a list, but its parser defaults to a scalar.
                "--lora_multiplier",
                "1.0",
                "--save_path",
                str(run / "samples"),
                "--output_type",
                "images",
            ],
        ),
    ]
