import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def test_reference_failure_writes_unproven_evidence_without_touching_installation(tmp_path: Path) -> None:
    checkout = tmp_path / "existing install"
    checkout.mkdir()
    marker = checkout / "keep.txt"
    marker.write_text("unchanged", encoding="utf-8")
    state = tmp_path / "settings.json"
    output = tmp_path / "outputs"
    state.write_text(
        json.dumps(
            {
                "version": 1,
                "checkout": str(checkout),
                "python": sys.executable,
                "output_root": str(output),
                "cache_root": str(tmp_path / "cache"),
            }
        ),
        encoding="utf-8",
    )
    result = subprocess.run(
        [sys.executable, "-m", "musubi_gui.reference", "wan", "--settings", str(state)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 2
    evidence = list(output.glob("wan-*/evidence.json"))
    assert len(evidence) == 1
    report = json.loads(evidence[0].read_text(encoding="utf-8"))
    assert report["support_gate"] == "unresolved"
    assert report["status"] == "blocked"
    assert "compatible model files" in " ".join(report["blockers"])
    assert sorted(p.name for p in checkout.iterdir()) == ["keep.txt"]
    assert marker.read_text(encoding="utf-8") == "unchanged"


def test_reference_child_overrides_inherited_hugging_face_cache_locations(tmp_path: Path) -> None:
    # The CLI uses only its project-owned Python, even when an old settings file names another one.
    subprocess.run(
        [shutil.which("uv") or "uv", "venv", "--python", sys.executable, str(tmp_path / "musubi-tuner/.venv")],
        check=True,
        capture_output=True,
        timeout=300,
    )
    state = tmp_path / "settings.json"
    output = tmp_path / "outputs"
    cache = tmp_path / "cache"
    state.write_text(
        json.dumps(
            {
                "version": 1,
                "checkout": str(tmp_path / "upstream"),
                "python": sys.executable,
                "output_root": str(output),
                "cache_root": str(cache),
            }
        ),
        encoding="utf-8",
    )
    env = {
        **os.environ,
        "PYTHONPATH": str(Path.cwd()),
        "MUSUBI_REFERENCE_PROBE": "1",
        "HF_HOME": str(tmp_path / "private-home"),
        "HF_HUB_CACHE": str(tmp_path / "private-hub"),
        "HUGGINGFACE_HUB_CACHE": str(tmp_path / "private-legacy"),
        "HF_XET_CACHE": str(tmp_path / "private-xet"),
    }
    result = subprocess.run(
        [sys.executable, "-m", "musubi_gui.reference", "wan", "--settings", str(state)],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 2
    report = json.loads(next(output.glob("wan-*/evidence.json")).read_text(encoding="utf-8"))
    actual = report["environment"]["reference_cache_environment"]
    assert all(Path(value).is_relative_to(cache) for value in actual.values())


def test_wan_rejects_bf16_sources_before_the_fp16_training_recipe(tmp_path: Path) -> None:
    models = tmp_path / "models"
    models.mkdir()
    model = models / "low-bf16.safetensors"
    header = {
        key: {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}
        for key in ["patch_embedding.weight", "blocks.0.cross_attn.k.weight"]
    }
    data = json.dumps(header).encode()
    model.write_bytes(len(data).to_bytes(8, "little") + data + b"\x00\x00")
    output = tmp_path / "output"
    state = tmp_path / "settings.json"
    state.write_text(
        json.dumps(
            {
                "version": 1,
                "checkout": str(tmp_path / "upstream"),
                "python": sys.executable,
                "model_roots": [str(models)],
                "models": {"wan_low": str(model)},
                "output_root": str(output),
                "cache_root": str(tmp_path / "cache"),
            }
        ),
        encoding="utf-8",
    )
    result = subprocess.run(
        [sys.executable, "-m", "musubi_gui.reference", "wan", "--settings", str(state)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 2
    report = json.loads(next(output.glob("wan-*/evidence.json")).read_text(encoding="utf-8"))
    assert any("wan_low: this reference recipe requires FP16" in message for message in report["blockers"])
    assert report["stages"] == []


def test_qwen21_reference_plans_an_image_scenario_with_model_folders(tmp_path: Path) -> None:
    from musubi_gui.reference import dataset_config, model_identity

    run, cache = tmp_path / "run", tmp_path / "cache"
    run.mkdir()
    dataset_config(run, cache, "qwen21")
    toml = (run / "dataset.toml").read_text(encoding="utf-8")
    assert "image_directory" in toml and "target_frames" not in toml and "resolution = [512, 512]" in toml
    folder = tmp_path / "transformer"
    folder.mkdir()
    header = json.dumps({"a": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}}).encode()
    (folder / "diffusion_pytorch_model-00001-of-00002.safetensors").write_bytes(
        len(header).to_bytes(8, "little") + header + bytes(2)
    )
    (folder / "config.json").write_text("{}", encoding="utf-8")
    identity = model_identity(folder)
    assert identity["bytes"] == 8 + len(header) + 2 + 2
    assert identity["header_sha256"]
