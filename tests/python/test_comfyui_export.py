"""ComfyUI copies of Qwen-Image 2.1 LoRAs, made when training ends and on request."""

import os
import time
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient
from helpers import acceptance_workspace, wait_for

from musubi_gui.outputs import output_router
from musubi_gui.runs import RunService
from musubi_gui.safetensors_file import safetensors_header


def completed_run(tmp_path: Path, family: str) -> tuple[TestClient, RunService, dict]:
    fixture = acceptance_workspace(tmp_path, qwen21=True)
    service = RunService(Path(fixture["state"]), fixture_mode=True, device_path=tmp_path / "device.sqlite")
    job = next(job for job in fixture["jobs"] if job["family"] == family)
    run = service.prepare(job["id"])
    wait_for(service, run["id"], "prepared")
    service.start(run["id"])
    completed = wait_for(service, run["id"], "completed", device_released=True)
    app = FastAPI()
    app.include_router(output_router(service))
    return TestClient(app), service, completed


def converted(service: RunService, run_id: str) -> dict:
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        run = service.get(run_id)
        if run.get("comfyui_state") in {"done", "failed"}:
            return run
        time.sleep(0.05)
    raise AssertionError(service.get(run_id))


def checkpoint(client: TestClient, run_id: str) -> dict:
    outputs = client.get(f"/api/runs/{run_id}/outputs").json()["outputs"]
    return next(item for item in outputs if item["kind"] == "checkpoint" and "-step" not in item["name"])


def test_a_qwen21_run_converts_its_loras_when_training_ends(tmp_path: Path) -> None:
    client, service, run = completed_run(tmp_path, "qwen21")
    try:
        assert converted(service, run["id"])["comfyui_state"] == "done"
        loras = [
            item
            for item in client.get(f"/api/runs/{run['id']}/outputs").json()["outputs"]
            if item["kind"] == "checkpoint"
        ]
        assert loras
        for lora in loras:
            source = Path(run["directory"], lora["path"])
            assert lora["comfyui"]["name"] == f"{source.stem}-comfyui.safetensors"
            assert Path(run["directory"], "comfyui", lora["comfyui"]["name"]).is_file()
    finally:
        service.close()


def test_a_newer_lora_write_converts_again_on_request(tmp_path: Path) -> None:
    client, service, run = completed_run(tmp_path, "qwen21")
    try:
        converted(service, run["id"])
        lora = checkpoint(client, run["id"])
        source = Path(run["directory"], lora["path"])
        before = source.read_bytes()
        copy = Path(run["directory"], "comfyui", f"{source.stem}-comfyui.safetensors")
        # A LoRA written after its copy has no current copy until it is converted again.
        stale = source.stat().st_mtime_ns - 1_000_000_000
        os.utime(copy, ns=(stale, stale))
        assert "comfyui" not in checkpoint(client, run["id"])
        converted_now = client.post(f"/api/runs/{run['id']}/outputs/{lora['id']}/comfyui")
        assert converted_now.status_code == 200, converted_now.text
        result = converted_now.json()
        assert copy.stat().st_mtime_ns > stale
        assert result["name"] == f"{source.stem}-comfyui.safetensors"
        metadata = safetensors_header(copy)["__metadata__"]
        assert (metadata["converted_from"], metadata["target"], metadata["prefix"]) == (
            source.name,
            "other",
            "transformer",
        )
        assert source.read_bytes() == before
        stamp = copy.stat().st_mtime_ns
        assert client.post(f"/api/runs/{run['id']}/outputs/{lora['id']}/comfyui").status_code == 200
        assert copy.stat().st_mtime_ns == stamp

        download = client.get(result["file_url"])
        assert download.status_code == 200
        assert download.headers["content-disposition"].endswith("-r1-comfyui.safetensors")
        # The copy is never listed as another checkpoint of the Run.
        names = [item["name"] for item in client.get(f"/api/runs/{run['id']}/outputs").json()["outputs"]]
        assert result["name"] not in names
    finally:
        service.close()


def test_other_models_and_samples_are_not_converted(tmp_path: Path) -> None:
    client, service, run = completed_run(tmp_path, "h3")
    try:
        lora = checkpoint(client, run["id"])
        refused = client.post(f"/api/runs/{run['id']}/outputs/{lora['id']}/comfyui")
        assert refused.status_code == 409
        assert "Qwen-Image 2.1" in refused.json()["detail"]
        assert not Path(run["directory"], "comfyui").exists()
        assert "comfyui_state" not in service.get(run["id"])
        assert client.get(f"/api/runs/{run['id']}/outputs/{lora['id']}/comfyui").status_code == 409
    finally:
        service.close()
