"""Qwen-Image 2.1 Runs through the synthetic checkout: stages, outputs, stop and resume."""

import json
from pathlib import Path

from helpers import acceptance_workspace, wait_for
from PIL import Image

from musubi_gui.job_models import Job, smoke_config
from musubi_gui.job_stages import build_stages
from musubi_gui.qwen21 import validate_qwen21
from musubi_gui.runs import RunService
from musubi_gui.settings import Settings


def qwen21_job(**config: object) -> Job:
    return Job(
        id="q",
        revision=3,
        name="Portrait",
        family="qwen21",
        config=smoke_config("qwen21").model_copy(update={"sample_prompt": "A cat", **config}),
    )


def stage_args(job: Job, tmp_path: Path) -> dict[str, list[str]]:
    settings = Settings(
        checkout="C:/checkout",
        python="C:/python.exe",
        models={"qwen21_dit": "C:/m/transformer", "qwen21_vae": "C:/m/vae", "qwen21_text": "C:/m/text_encoder"},
    )
    stages = build_stages(job, settings, tmp_path / "run", tmp_path / "cache", {"image"})
    return {stage.name: stage.args for stage in stages}


def value(args: list[str], flag: str) -> str:
    return args[args.index(flag) + 1]


def scripts(args: list[str]) -> set[str]:
    return {Path(arg).name for arg in args if arg.endswith(".py")}


def test_qwen21_job_plans_the_dedicated_upstream_scripts(tmp_path: Path) -> None:
    args = stage_args(qwen21_job(width=768, height=512, rank=8, alpha=8, blocks_to_swap=12), tmp_path)
    assert list(args) == ["latent_cache", "text_cache", "train", "generate"]
    assert scripts(args["latent_cache"]) == {"qwen_image_21_cache_latents.py"}
    assert scripts(args["text_cache"]) == {"qwen_image_21_cache_text_encoder_outputs.py"}
    assert value(args["latent_cache"], "--vae") == "C:/m/vae"
    assert value(args["text_cache"], "--text_encoder") == "C:/m/text_encoder" and "--fp8_vl" in args["text_cache"]
    train = args["train"]
    assert scripts(train) == {"qwen_image_21_train_network.py"}
    assert value(train, "--network_module") == "networks.lora_qwen_image_21"
    assert (value(train, "--network_dim"), value(train, "--network_alpha")) == ("8", "8")
    assert value(train, "--timestep_sampling") == "qwen_shift" and "--discrete_flow_shift" not in train
    assert {"--fp8_base", "--fp8_scaled", "--sdpa", "--gradient_checkpointing"} <= set(train)
    assert value(train, "--blocks_to_swap") == "12"
    generate = args["generate"]
    assert "qwen_image_21_generate_image.py" in scripts(generate)
    index = generate.index("--image_size")
    assert generate[index + 1 : index + 3] == ["512", "768"]
    assert "--video_size" not in generate and "--video_length" not in generate
    assert value(generate, "--lora_weight").endswith("Portrait-r3.safetensors")
    assert value(generate, "--prompt") == "A cat"


def test_qwen21_without_fp8_scaling_loads_bf16_weights(tmp_path: Path) -> None:
    args = stage_args(qwen21_job(fp8_scaled=False, timestep_sampling="shift", discrete_flow_shift=2.5), tmp_path)
    assert not {"--fp8_base", "--fp8_scaled"} & set(args["train"])
    assert "--fp8_scaled" not in args["generate"]
    assert value(args["train"], "--timestep_sampling") == "shift"
    assert value(args["train"], "--discrete_flow_shift") == "2.5"


def test_qwen21_previews_load_the_text_encoder_and_vae(tmp_path: Path) -> None:
    train = stage_args(qwen21_job(preview_every=50), tmp_path)["train"]
    assert value(train, "--sample_every_n_steps") == "50"
    assert value(train, "--text_encoder") == "C:/m/text_encoder" and value(train, "--vae") == "C:/m/vae"
    assert "--fp8_vl" in train


def test_qwen21_components_reject_unsupported_formats(tmp_path: Path) -> None:
    def safetensors(file: Path, tensors: dict[str, dict[str, object]]) -> None:
        header = json.dumps(tensors).encode()
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(len(header).to_bytes(8, "little") + header)

    folder = tmp_path / "transformer"
    safetensors(folder / "diffusion_pytorch_model-00001-of-00002.safetensors", {"a": {"dtype": "BF16"}})
    (folder / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "vae").mkdir()
    gguf = tmp_path / "text.gguf"
    gguf.write_bytes(b"GGUF")
    errors = validate_qwen21(
        Settings(models={"qwen21_dit": str(folder), "qwen21_vae": str(tmp_path / "vae"), "qwen21_text": str(gguf)})
    )
    assert not any(error.startswith("qwen21_dit") for error in errors)
    assert any(error.startswith("qwen21_vae") and "config.json" in error for error in errors)
    assert any(error.startswith("qwen21_text") and "GGUF" in error for error in errors)
    fp8 = tmp_path / "fp8.safetensors"
    safetensors(fp8, {"blocks.0.weight": {"dtype": "F8_E4M3"}})
    nvfp4 = tmp_path / "nvfp4.safetensors"
    safetensors(nvfp4, {"blocks.0.qweight": {"dtype": "U8"}})
    errors = validate_qwen21(
        Settings(models={"qwen21_dit": str(fp8), "qwen21_vae": str(nvfp4), "qwen21_text": str(fp8)})
    )
    assert any(error.startswith("qwen21_dit") and "quantization metadata" in error for error in errors)
    assert any(error.startswith("qwen21_vae") and "NVFP4" in error for error in errors)
    assert any(error.startswith("qwen21_text") and "FP8" in error for error in errors)


def test_qwen21_run_trains_and_writes_an_image_sample(tmp_path: Path) -> None:
    fixture = acceptance_workspace(tmp_path, qwen21=True)
    service = RunService(Path(fixture["state"]), fixture_mode=True, device_path=tmp_path / "device.sqlite")
    try:
        job = next(job for job in fixture["jobs"] if job["family"] == "qwen21")
        run = service.prepare(job["id"])
        prepared = wait_for(service, run["id"], "prepared")
        dataset = Path(prepared["directory"], "config", "dataset.toml").read_text(encoding="utf-8")
        assert "image_directory" in dataset and "video_directory" not in dataset
        train = next(stage["args"] for stage in prepared["stages"] if stage["name"] == "train")
        assert value(train, "--family") == "qwen21"
        service.start(run["id"])
        completed = wait_for(service, run["id"], "completed")
        assert completed["checkpoints"]
        sample = Path(completed["directory"], "samples", "sample.png")
        with Image.open(sample) as image:
            assert image.size == (512, 512)
        assert completed["samples"][0]["status"] == "playable"
    finally:
        service.close()


def test_qwen_shift_passes_its_sigmoid_scale(tmp_path: Path) -> None:
    train = stage_args(qwen21_job(sigmoid_scale=1.5), tmp_path)["train"]
    assert value(train, "--timestep_sampling") == "qwen_shift"
    assert value(train, "--sigmoid_scale") == "1.5"


def test_a_model_folder_identity_changes_when_a_file_inside_is_replaced(tmp_path: Path) -> None:
    from musubi_gui.snapshots import model_identity

    folder = tmp_path / "vae"
    folder.mkdir()
    (folder / "config.json").write_text("{}", encoding="utf-8")
    weights = folder / "diffusion_pytorch_model.safetensors"
    header = json.dumps({"a": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}}).encode()
    weights.write_bytes(len(header).to_bytes(8, "little") + header + bytes(2))
    before = model_identity(folder)
    assert model_identity(folder) == before
    header = json.dumps({"b": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]}}).encode()
    weights.write_bytes(len(header).to_bytes(8, "little") + header + bytes(4))
    assert model_identity(folder) != before
