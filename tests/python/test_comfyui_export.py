"""ComfyUI copies of Qwen-Image 2.1 LoRAs, made on request beside the Run's checkpoints."""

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


def checkpoint(client: TestClient, run_id: str) -> dict:
    outputs = client.get(f"/api/runs/{run_id}/outputs").json()["outputs"]
    return next(item for item in outputs if item["kind"] == "checkpoint" and "-step" not in item["name"])


def test_a_qwen21_lora_converts_once_into_its_own_folder(tmp_path: Path) -> None:
    client, service, run = completed_run(tmp_path, "qwen21")
    try:
        lora = checkpoint(client, run["id"])
        source = Path(run["directory"], lora["path"])
        before = source.read_bytes()
        converted = client.post(f"/api/runs/{run['id']}/outputs/{lora['id']}/comfyui")
        assert converted.status_code == 200, converted.text
        result = converted.json()
        copy = Path(run["directory"], "comfyui", result["name"])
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
        assert client.get(f"/api/runs/{run['id']}/outputs/{lora['id']}/comfyui").status_code == 409
    finally:
        service.close()
