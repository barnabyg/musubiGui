"""Qwen-Image 2.1 text-to-image LoRA recipe for the pinned musubi-tuner revision."""

from pathlib import Path

from musubi_gui.families import COMPONENTS
from musubi_gui.recipe import CAPTION, Stage, cli, python_args
from musubi_gui.safetensors_file import safetensors_header
from musubi_gui.settings import Settings

# Upstream: the number must be less than the default model's 32 transformer blocks.
QWEN21_MAX_BLOCKS_TO_SWAP = 31
TRAIN_SCRIPT = "qwen_image_21_train_network.py"


def _weights(path: Path) -> Path | None:
    """The file whose header represents a component: itself, or a folder's first safetensors shard."""
    if path.is_file():
        return path
    shards = sorted(path.glob("*.safetensors"))
    return shards[0] if shards else None


def validate_qwen21(settings: Settings) -> list[str]:
    errors = []
    for name in COMPONENTS["qwen21"]:
        value = settings.models.get(name, "")
        path = Path(value)
        if not value or not (path.is_file() or path.is_dir()):
            errors.append(f"Missing {name}; choose the Qwen-Image 2.1 model folder or safetensors file in Settings.")
            continue
        if path.is_dir() and not (path / "config.json").is_file():
            errors.append(f"{name}: a model folder needs its config.json, as in the Qwen/Qwen-Image-2.1 layout.")
            continue
        weights = _weights(path)
        if weights is None or weights.suffix != ".safetensors":
            errors.append(
                f"{name}: use BF16 safetensors or the Diffusers folder; GGUF and other formats are unsupported."
            )
            continue
        try:
            header = safetensors_header(weights)
        except (OSError, ValueError):
            errors.append(f"{name}: cannot read the safetensors header of {weights.name}.")
            continue
        tensors = {key: value for key, value in header.items() if isinstance(value, dict)}
        dtypes = {str(value.get("dtype", "")) for value in tensors.values()}
        if any("qweight" in key or "qzeros" in key for key in tensors) or any(
            dtype.startswith("F4") for dtype in dtypes
        ):
            errors.append(f"{name}: NVFP4/AWQ weights are unsupported. Use the released BF16 weights.")
        elif any(dtype.startswith("F8") for dtype in dtypes):
            if name == "qwen21_text":
                errors.append("qwen21_text: use BF16 or FP32 text encoder weights; FP8 files are unsupported.")
            elif not any("scale" in key for key in tensors):
                errors.append(
                    f"{name}: prequantized FP8 weights without quantization metadata are unsupported; "
                    "use BF16 weights with FP8 scaling."
                )
    return errors


def qwen21_stages(settings: Settings, run: Path, cache: Path) -> list[Stage]:
    model = settings.models
    dataset = str(run / "dataset.toml")
    return [
        Stage(
            "fixture",
            [*python_args(settings), str(Path(__file__).with_name("fixture.py")), "qwen21", str(run / "fixture")],
        ),
        Stage(
            "latent_cache",
            cli(
                settings,
                "qwen_image_21_cache_latents.py",
                "--dataset_config",
                dataset,
                "--vae",
                model["qwen21_vae"],
                "--batch_size",
                "1",
                "--num_workers",
                "1",
            ),
        ),
        Stage(
            "text_cache",
            cli(
                settings,
                "qwen_image_21_cache_text_encoder_outputs.py",
                "--dataset_config",
                dataset,
                "--text_encoder",
                model["qwen21_text"],
                "--fp8_vl",
                "--batch_size",
                "1",
                "--num_workers",
                "1",
            ),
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
                "--dataset_config",
                dataset,
                "--dit",
                model["qwen21_dit"],
                "--network_module",
                "networks.lora_qwen_image_21",
                "--network_dim",
                "4",
                "--network_alpha",
                "4",
                "--sdpa",
                "--mixed_precision",
                "bf16",
                "--fp8_base",
                "--fp8_scaled",
                "--gradient_checkpointing",
                "--blocks_to_swap",
                "16",
                "--optimizer_type",
                "AdamW",
                "--learning_rate",
                "1e-4",
                "--timestep_sampling",
                "qwen_shift",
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
                "qwen21-reference",
            ],
        ),
        Stage(
            "generate",
            cli(
                settings,
                "qwen_image_21_generate_image.py",
                "--dit",
                model["qwen21_dit"],
                "--vae",
                model["qwen21_vae"],
                "--text_encoder",
                model["qwen21_text"],
                "--fp8_vl",
                "--fp8_scaled",
                "--blocks_to_swap",
                "16",
                "--attn_mode",
                "sdpa",
                "--image_size",
                "512",
                "512",
                "--infer_steps",
                "4",
                "--seed",
                "42",
                "--prompt",
                CAPTION,
                "--lora_weight",
                str(run / "checkpoints/qwen21-reference.safetensors"),
                "--save_path",
                str(run / "samples"),
                "--output_type",
                "images",
            ),
        ),
    ]
