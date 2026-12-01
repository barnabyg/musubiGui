"""Qwen-Image 2.1 Jobs: drafts, defaults, exports and conversion."""

from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from musubi_gui.job_models import JobDraft, JobExport, default_config, smoke_config
from musubi_gui.jobs_api import jobs_router


def client_for(root: Path) -> TestClient:
    app = FastAPI()
    app.include_router(jobs_router(root))
    return TestClient(app)


def test_new_qwen21_draft_is_a_realistic_image_lora() -> None:
    config = default_config("qwen21")
    assert (config.width, config.height, config.frames) == (1024, 1024, 1)
    assert (config.rank, config.alpha) == (16, 16)
    assert config.recipe == "text-to-image"
    assert config.timestep_sampling == "qwen_shift"
    assert config.fp8_scaled and not config.block_swap_h2d_only
    assert 0 <= config.blocks_to_swap < 32
    assert (config.steps, config.save_every, config.save_state, config.sample_prompt) == (2000, 100, True, "")


def test_qwen21_fields_missing_from_a_saved_draft_resolve_to_the_fixed_smoke_values() -> None:
    draft = JobDraft.model_validate({"name": "Sparse", "family": "qwen21", "config": {"steps": 9}})
    assert draft.config.steps == 9
    smoke = smoke_config("qwen21")
    assert draft.config.model_copy(update={"steps": smoke.steps}) == smoke
    assert (smoke.width, smoke.height, smoke.frames, smoke.timestep_sampling) == (512, 512, 1, "qwen_shift")


def test_qwen21_job_round_trips_through_the_api_and_export(tmp_path: Path) -> None:
    client = client_for(tmp_path)
    assert client.get("/api/jobs/defaults/qwen21").json()["width"] == 1024
    job = client.post(
        "/api/jobs",
        json={"name": "Portrait", "family": "qwen21", "config": {"components": {"qwen21_dit": "C:/m/dit"}}},
    ).json()
    assert job["family"] == "qwen21"
    assert client_for(tmp_path).get(f"/api/jobs/{job['id']}").json() == job
    exported = client.get(f"/api/jobs/{job['id']}/export").json()
    assert JobExport.model_validate(exported).draft.family == "qwen21"
    imported = client.post("/api/jobs/import", json=exported).json()
    assert imported["config"] == {**job["config"], "components": imported["config"]["components"]}


def test_existing_wan_and_h3_defaults_are_unchanged() -> None:
    wan, h3 = default_config("wan"), default_config("h3")
    assert (wan.width, wan.height, wan.frames, wan.timestep_sampling) == (832, 480, 33, "shift")
    assert (h3.width, h3.height, h3.frames, h3.timestep_sampling) == (640, 352, 124, "uniform")


def test_conversion_to_qwen21_takes_its_image_defaults_and_back(tmp_path: Path) -> None:
    client = client_for(tmp_path)
    defaults = client.get("/api/jobs/defaults/wan").json()
    wan = client.post("/api/jobs", json={"name": "Wan", "family": "wan", "config": {**defaults, "steps": 700}}).json()
    converted = client.post(
        f"/api/jobs/{wan['id']}/convert", json={"family": "qwen21", "revision": 1, "confirmed": True}
    ).json()
    assert converted["family"] == "qwen21"
    config = converted["config"]
    assert (config["width"], config["height"], config["frames"], config["steps"]) == (1024, 1024, 1, 700)
    assert config["timestep_sampling"] == "qwen_shift"
    back = client.post(f"/api/jobs/{wan['id']}/convert", json={"family": "h3", "revision": 2, "confirmed": True}).json()
    assert (back["config"]["frames"], back["config"]["timestep_sampling"], back["config"]["steps"]) == (
        124,
        "uniform",
        700,
    )
