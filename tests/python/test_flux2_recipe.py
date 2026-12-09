"""FLUX.2 dev model checks and the pinned CPU prompt adapters."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from musubi_gui import flux2_processor
from musubi_gui.flux2 import FIRST_SHARD, flux2_stages, text_shards, validate_flux2
from musubi_gui.flux2_generate import use_cpu
from musubi_gui.settings import Settings
from musubi_gui.timed_trainer import TRAINERS, cpu_sample_prompts


def weight(path: Path, key: str, shape: list[int], dtype: str = "BF16") -> None:
    header = json.dumps({key: {"shape": shape, "dtype": dtype, "data_offsets": [0, 2]}}).encode()
    path.write_bytes(len(header).to_bytes(8, "little") + header + b"xx")


@pytest.fixture
def models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.setattr(flux2_processor, "available", lambda: True)
    dit, ae, first = tmp_path / "flux2-dev.safetensors", tmp_path / "ae.safetensors", tmp_path / FIRST_SHARD
    weight(dit, "img_in.weight", [6144, 128])
    weight(ae, "bn.running_mean", [128], "F32")
    weight(first, "language_model.model.embed_tokens.weight", [131072, 5120])
    for path in text_shards(first)[1:]:
        weight(path, "language_model.model.layers.weight", [1])
    return Settings(models={"flux2_dit": str(dit), "flux2_vae": str(ae), "flux2_text": str(first)})


def test_validate_complete_release_and_report_each_bad_shard(models: Settings) -> None:
    assert validate_flux2(models) == []
    shards = text_shards(Path(models.models["flux2_text"]))
    assert len(shards) == 10
    shards[1].write_bytes(shards[1].read_bytes()[:-1])
    shards[-1].unlink()
    errors = validate_flux2(models)
    assert len(errors) == 2
    assert shards[1].name in errors[0] and "incomplete" in errors[0]
    assert shards[-1].name in errors[1] and "missing" in errors[1]


def test_wrong_model_variant_quantization_processor_and_first_shard(
    models: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(flux2_processor, "available", lambda: False)
    dit = Path(models.models["flux2_dit"])
    weight(dit, "img_in.weight", [3072, 128])
    assert "flux2-dev.safetensors transformer" in validate_flux2(models)[0]
    weight(dit, "img_in.weight", [6144, 128], "F8_E4M3")
    weight(Path(models.models["flux2_vae"]), "wrong", [128])
    models.models["flux2_text"] = str(text_shards(Path(models.models["flux2_text"]))[1])
    errors = validate_flux2(models)
    assert "BF16" in errors[0] and "ae.safetensors" in errors[1]
    assert FIRST_SHARD in errors[2]
    assert errors[3] == flux2_processor.MISSING


def test_recipe_uses_qualified_flags_and_explicit_multiplier(models: Settings, tmp_path: Path) -> None:
    stages = {stage.name: stage.args for stage in flux2_stages(models, tmp_path, tmp_path)}
    assert list(stages) == ["fixture", "latent_cache", "text_cache", "train", "generate"]
    for name in ("latent_cache", "text_cache", "train", "generate"):
        args = stages[name]
        assert args[args.index("--model_version") + 1] == "dev"
        assert "--fp8_text_encoder" not in args
    cache = stages["text_cache"]
    assert cache[cache.index("--device") + 1] == "cpu"
    train = stages["train"]
    assert TRAINERS["flux2"] == ("flux_2_train_network", "Flux2NetworkTrainer")
    assert {"--fp8_base", "--fp8_scaled", "--gradient_checkpointing", "--sdpa"} <= set(train)
    for flag, value in {
        "--network_module": "networks.lora_flux_2",
        "--network_dim": "8",
        "--network_alpha": "8",
        "--timestep_sampling": "flux2_shift",
        "--optimizer_type": "AdamW8bit",
        "--blocks_to_swap": "29",
        "--text_encoder": models.models["flux2_text"],
    }.items():
        assert train[train.index(flag) + 1] == value
    generate = stages["generate"]
    assert [Path(arg).name for arg in generate if arg.endswith(".py")] == [
        "flux2_generate.py",
        "flux_2_generate_image.py",
    ]
    assert generate[generate.index("--lora_multiplier") + 1] == "1.0"
    assert generate[generate.index("--embedded_cfg_scale") + 1] == "4.0"


def test_native_and_standalone_prompts_use_cpu_without_moving_denoiser() -> None:
    class Trainer:
        def process_sample_prompts(self, args, accelerator, sample_prompts):
            return args, accelerator.device, sample_prompts

    accelerator = SimpleNamespace(device="cuda")
    threads = []
    torch = SimpleNamespace(device=str, get_num_threads=lambda: 1, set_num_threads=threads.append)
    cpu_sample_prompts(Trainer, torch)
    assert Trainer().process_sample_prompts("args", accelerator, "prompts") == ("args", "cpu", "prompts")
    assert accelerator.device == "cuda"
    assert 1 <= threads[0] <= 8 and threads[1:] == [1]
    generator = SimpleNamespace(prepare_text_inputs=lambda args, device, shared: (args, device, shared))
    use_cpu(generator, "cpu")
    assert generator.prepare_text_inputs("args", "cuda", "shared") == ("args", "cpu", "shared")
