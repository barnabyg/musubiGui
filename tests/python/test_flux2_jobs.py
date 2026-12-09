"""FLUX.2 job contracts shared by the editor, review and execution."""

import tomllib
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from musubi_gui.job_models import Job, JobDataset, smoke_config
from musubi_gui.job_stages import build_stages
from musubi_gui.job_validation import configuration_errors
from musubi_gui.jobs_api import jobs_router
from musubi_gui.preview import preview_prompt
from musubi_gui.settings import Settings
from musubi_gui.training_sections import dataset_toml, plan_sections


def test_flux2_defaults_conversion_presets_and_export(tmp_path: Path) -> None:
    app = FastAPI()
    app.include_router(jobs_router(tmp_path))
    client = TestClient(app)
    defaults = client.get("/api/jobs/defaults/flux2").json()
    assert (defaults["width"], defaults["height"], defaults["frames"]) == (1024, 1024, 1)
    assert defaults["enable_bucket"] and defaults["bucket_no_upscale"]
    assert (defaults["rank"], defaults["alpha"], defaults["learning_rate"]) == (8, 8, 0.0001)
    assert (defaults["optimizer"], defaults["timestep_sampling"]) == ("AdamW8bit", "flux2_shift")
    assert defaults["fp8_scaled"] and defaults["gradient_checkpointing"]
    assert (defaults["blocks_to_swap"], defaults["sample_steps"]) == (29, 50)

    wan = client.post("/api/jobs", json={"family": "wan", "config": client.get("/api/jobs/defaults/wan").json()}).json()
    route = f"/api/jobs/{wan['id']}"
    converted = client.post(f"{route}/convert", json={"family": "flux2", "revision": 1, "confirmed": True}).json()
    assert converted["family"] == "flux2"
    assert (converted["config"]["frames"], converted["config"]["recipe"]) == (1, "text-to-image")
    assert converted["config"]["timestep_sampling"] == "flux2_shift"
    changes = client.post(f"{route}/convert", json={"family": "wan", "revision": 2}).json()["changes"]
    assert {"field": "sample_guidance", "before": 4.0, "after": None} in changes
    smoke = client.post(f"{route}/apply-preset", json={"preset_id": "smoke-flux2", "revision": 2}).json()
    assert (smoke["config"]["width"], smoke["config"]["steps"]) == (512, 4)
    measured = client.post(
        f"{route}/apply-preset", json={"preset_id": "measured-flux2-1024x1024-r8", "revision": 3}
    ).json()
    assert (measured["config"]["width"], measured["config"]["steps"]) == (1024, 4)
    exported = client.get(f"{route}/export").json()
    imported = client.post("/api/jobs/import", json=exported).json()
    assert imported["family"] == "flux2" and imported["config"] == measured["config"]


def flux_job(**overrides: object) -> Job:
    return Job(
        id="example",
        revision=2,
        family="flux2",
        datasets=[JobDataset(dataset_id="images")],
        config=smoke_config("flux2").model_copy(update=overrides),
    )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"width": 520}, "multiples of 16"),
        ({"sample_height": 520}, "multiples of 16"),
        ({"sample_guidance": -1}, "Sample guidance"),
        ({"frames": 5}, "single images"),
        ({"sample_frames": 5}, "single images"),
        ({"blocks_to_swap": 30}, "between 0 and 29"),
        ({"blocks_to_swap": -1}, "between 0 and 29"),
        ({"fp8_scaled": False}, "scaled FP8"),
        ({"timestep_sampling": "qwen_shift"}, "FLUX.2 shift"),
        ({"recipe": "guidance-loss"}, "text-to-image"),
        ({"components": {"qwen21_text": "wrong"}}, "component keys"),
    ],
)
def test_flux2_review_blocks_incompatible_controls(change: dict[str, object], message: str) -> None:
    assert any(message in error for error in configuration_errors(flux_job(**change)))


def test_flux2_stages_use_image_geometry_and_job_overrides(tmp_path: Path) -> None:
    job = flux_job(
        sample_guidance=3.5,
        width=528,
        sample_height=768,
        rank=12,
        blocks_to_swap=22,
        components={"flux2_text": "override"},
    )
    assert not configuration_errors(job)
    sections = plan_sections(job, [], tmp_path, tmp_path / "cache")
    assert "image_directory" in tomllib.loads(dataset_toml(job, sections))["datasets"][0]
    settings = Settings(
        checkout="trainer", python="python", models={"flux2_dit": "dit", "flux2_vae": "vae", "flux2_text": "default"}
    )
    args = {stage.name: stage.args for stage in build_stages(job, settings, tmp_path, tmp_path / "cache", {"image"})}
    text = args["text_cache"]
    assert text[text.index("--text_encoder") + 1] == "override"
    assert text[text.index("--device") + 1] == "cpu"
    train = args["train"]
    assert train[train.index("--network_dim") + 1] == "12"
    assert train[train.index("--blocks_to_swap") + 1] == "22"
    assert train[train.index("--timestep_sampling") + 1] == "flux2_shift"
    generate = args["generate"]
    assert preview_prompt(job)[0]["guidance_scale"] == 3.5
    assert generate[generate.index("--embedded_cfg_scale") + 1] == "3.5"
    start = generate.index("--image_size") + 1
    assert generate[start : start + 2] == ["768", "528"]
    assert "--video_length" not in generate
    assert generate[generate.index("--lora_multiplier") + 1] == "1.0"
