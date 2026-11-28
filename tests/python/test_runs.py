import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from helpers import acceptance_workspace, wait_for

from musubi_gui.recipe import Stage
from musubi_gui.run_store import DeviceLease
from musubi_gui.runs import ExecutionPlan, RunService
from musubi_gui.runs_api import runs_router
from musubi_gui.settings import Settings
from musubi_gui.snapshots import checkout_identity


def plan(root: Path, name: str = "one", delay: float = 0.05) -> ExecutionPlan:
    work = root / name
    work.mkdir()
    script = work / "stage.py"
    script.write_text(
        "import pathlib,time\n"
        f"time.sleep({delay})\n"
        "print('cache complete', flush=True)\n"
        "pathlib.Path('cache.safetensors').write_bytes(b'cache')\n",
        encoding="utf-8",
    )
    settings = Settings(
        checkout=str(work), python=sys.executable, output_root=str(root / "output"), cache_root=str(root / "cache")
    )
    return ExecutionPlan(
        job={"id": name, "revision": 1, "family": "wan", "name": name},
        settings=settings,
        manifest={"items": [{"path": "cube.mp4", "sha256": "example", "caption": {"text": "red square"}}]},
        directory=work,
        cache=work,
        stages=[Stage("latent_cache", [sys.executable, str(script)])],
        fingerprint=name,
    )


def wait_for_training_worker(service: RunService, run_id: str, child_ready: Path | None = None) -> None:
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        if "training" in service.logs(run_id) and (child_ready is None or child_ready.is_file()):
            return
        assert service.get(run_id)["status"] != "failed", service.get(run_id)
        time.sleep(0.02)
    raise AssertionError(service.get(run_id))


def test_preparation_persists_logs_and_deduplicates_requests(tmp_path: Path) -> None:
    service = RunService(tmp_path / "state", device_path=tmp_path / "gpu.sqlite")
    try:
        execution = plan(tmp_path)
        run = service.submit(execution)
        assert service.submit(execution)["id"] == run["id"]
        prepared = wait_for(service, run["id"], "prepared")
        assert prepared["stages"][0]["exit_code"] == 0
        assert "cache complete" in service.logs(run["id"])
    finally:
        service.close()
    restarted = RunService(tmp_path / "state", device_path=tmp_path / "gpu.sqlite")
    try:
        assert restarted.get(run["id"])["status"] == "prepared"
        assert restarted.get(run["id"])["manifest"]["items"][0]["caption"]["text"] == "red square"
    finally:
        restarted.close()


def test_failed_preparation_is_visible_and_retry_preserves_the_original_inputs(tmp_path: Path) -> None:
    service = RunService(tmp_path / "state", device_path=tmp_path / "gpu.sqlite")
    try:
        execution = plan(tmp_path)
        execution.stages.insert(0, Stage("text_cache", [sys.executable, "-c", "raise SystemExit(3)"]))
        run = service.submit(execution)
        failed = wait_for(service, run["id"], "failed")
        assert "exited 3" in failed["error"]
        assert failed["processes"] == []
        retried = service.retry(run["id"])
        assert retried["manifest"] == run["manifest"]
        assert retried["id"] != run["id"]
        assert retried["retry_of"] == run["id"]
        wait_for(service, retried["id"], "failed")
    finally:
        service.close()


def test_start_runs_training_once_and_keeps_the_prepared_job_revision(tmp_path: Path) -> None:
    service = RunService(tmp_path / "state", device_path=tmp_path / "gpu.sqlite")
    try:
        execution = plan(tmp_path)
        train = execution.directory / "train.py"
        train.write_text(
            "import pathlib,time\ntime.sleep(.2)\nprint('step 1/2',flush=True)\npathlib.Path('test.safetensors').write_bytes(b'checkpoint')\n",
            encoding="utf-8",
        )
        execution.stages.append(Stage("train", [sys.executable, str(train)]))
        run = service.submit(execution)
        wait_for(service, run["id"], "prepared")
        started = service.start(run["id"])
        assert service.start(run["id"])["id"] == started["id"]
        completed = wait_for(service, run["id"], "completed")
        assert completed["job"]["revision"] == 1
        assert completed["exit_code"] == 0
        assert "step 1/2" in service.logs(run["id"])
    finally:
        service.close()


def training_plan(root: Path, name: str = "one", *, fail_cache: bool = False) -> ExecutionPlan:
    execution = plan(root, name)
    train = execution.directory / "train.py"
    train.write_text(
        "import pathlib\npathlib.Path('test.safetensors').write_bytes(b'checkpoint')\n",
        encoding="utf-8",
    )
    execution.stages.append(Stage("train", [sys.executable, str(train)]))
    if fail_cache:
        execution.stages.insert(0, Stage("text_cache", [sys.executable, "-c", "raise SystemExit(3)"]))
    return execution


def test_capabilities_report_qualified_saved_state_restoration(tmp_path: Path) -> None:
    service = RunService(tmp_path / "state", device_path=tmp_path / "gpu.sqlite", autostart=False)
    app = FastAPI()
    app.include_router(runs_router(service))
    try:
        resume = TestClient(app).get("/api/runs/capabilities").json()["resume"]
    finally:
        service.close()
    # Qualified on the target GPU by docs/reference/evidence/h3-resume.json and wan-resume.json.
    assert resume.startswith("Saved-state restoration is qualified on the target GPU for H3 and alternating Wan")
    assert "LoRA weights alone are not resumable state" in resume


@pytest.mark.parametrize("together", [False, True])
def test_execution_clock_excludes_queue_and_separate_preparation_and_survives_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, together: bool
) -> None:
    now = "2026-11-15T09:00:00+00:00"
    monkeypatch.setattr("musubi_gui.run_execution.utc_now", lambda: now)
    root = tmp_path / "state"
    device = tmp_path / "gpu.sqlite"
    service = RunService(root, device_path=device, autostart=False)
    app = FastAPI()
    app.include_router(runs_router(service))
    client = TestClient(app)
    run = service.submit(training_plan(tmp_path), start_after_prepare=together)
    assert client.get(f"/api/runs/{run['id']}").json().get("execution_started") is None
    now = "2026-11-15T10:00:00+00:00"
    service.start_worker()
    try:
        if not together:
            prepared = wait_for(service, run["id"], "prepared")
            assert prepared.get("execution_started") is None
            now = "2026-11-15T12:00:00+00:00"
            client.post(f"/api/runs/{run['id']}/start")
        wait_for(service, run["id"], "completed")
        record = client.get(f"/api/runs/{run['id']}").json()
        assert record["execution_started"] == ("2026-11-15T10:00:00+00:00" if together else now)
        assert record["finished"] == now
    finally:
        service.close()
    restarted = RunService(root, device_path=device, autostart=False)
    assert restarted.get(run["id"])["execution_started"] == record["execution_started"]
    assert restarted.get(run["id"])["finished"] == record["finished"]


def test_prepare_and_start_trains_without_another_request(tmp_path: Path) -> None:
    service = RunService(tmp_path / "state", device_path=tmp_path / "gpu.sqlite")
    try:
        run = service.submit(training_plan(tmp_path), start_after_prepare=True)
        completed = wait_for(service, run["id"], "completed")
        assert [stage["status"] for stage in completed["stages"]] == ["completed", "completed"]
    finally:
        service.close()


def test_failed_preparation_does_not_start_training(tmp_path: Path) -> None:
    service = RunService(tmp_path / "state", device_path=tmp_path / "gpu.sqlite")
    try:
        run = service.submit(training_plan(tmp_path, fail_cache=True), start_after_prepare=True)
        failed = wait_for(service, run["id"], "failed")
        assert next(stage for stage in failed["stages"] if stage["name"] == "train")["status"] == "pending"
    finally:
        service.close()


def test_prepare_alone_stays_prepared(tmp_path: Path) -> None:
    service = RunService(tmp_path / "state", device_path=tmp_path / "gpu.sqlite")
    try:
        run = service.submit(training_plan(tmp_path))
        prepared = wait_for(service, run["id"], "prepared", device_released=True)
        assert prepared["start_after_prepare"] is False
        assert next(stage for stage in prepared["stages"] if stage["name"] == "train")["status"] == "pending"
    finally:
        service.close()


def test_prepare_and_start_queues_behind_work_holding_the_gpu_and_survives_restart(tmp_path: Path) -> None:
    device = tmp_path / "gpu.sqlite"
    service = RunService(tmp_path / "state", device_path=device, autostart=False)
    run = service.submit(training_plan(tmp_path), start_after_prepare=True)
    service.close()
    other = DeviceLease(tmp_path / "other", device)
    assert other.acquire("other-work", {})
    restarted = RunService(tmp_path / "state", device_path=device)
    try:
        assert restarted.get(run["id"])["status"] == "pending_preparation"
        other.release("other-work")
        wait_for(restarted, run["id"], "completed")
    finally:
        restarted.close()


def test_repeated_prepare_and_start_asks_the_unfinished_run_to_continue(tmp_path: Path) -> None:
    device = tmp_path / "gpu.sqlite"
    service = RunService(tmp_path / "state", device_path=device, autostart=False)
    run = service.submit(training_plan(tmp_path))
    assert service._start_when_prepared(run["id"])["start_after_prepare"] is True
    service.close()
    restarted = RunService(tmp_path / "state", device_path=device)
    try:
        wait_for(restarted, run["id"], "completed")
    finally:
        restarted.close()
    # Already prepared: it joins the queue straight away, whatever has happened since.
    service = RunService(tmp_path / "second", device_path=device)
    try:
        prepared = service.submit(training_plan(tmp_path, "two"))
        wait_for(service, prepared["id"], "prepared", device_released=True)
        assert service._start_when_prepared(prepared["id"])["status"] in {"pending_training", "training", "completed"}
        wait_for(service, prepared["id"], "completed")
    finally:
        service.close()


def test_h3_preparation_rejects_missing_unconditional_guidance_cache(tmp_path: Path) -> None:
    service = RunService(tmp_path / "state", device_path=tmp_path / "gpu.sqlite")
    try:
        execution = plan(tmp_path)
        execution.job["family"] = "h3"
        execution.stages = [Stage("text_cache", [sys.executable, "-c", "print('partial cache')"])]
        run = service.submit(execution)
        failed = wait_for(service, run["id"], "failed")
        assert "unconditional guidance cache" in failed["error"]
    finally:
        service.close()


def test_queue_order_and_cancellation_survive_restart(tmp_path: Path) -> None:
    state, device = tmp_path / "state", tmp_path / "gpu.sqlite"
    service = RunService(state, device_path=device)
    ids = []
    try:
        for name in ["first", "second"]:
            execution = plan(tmp_path, name)
            script = execution.directory / "train.py"
            script.write_text(
                "import pathlib\npathlib.Path('final.safetensors').write_bytes(b'checkpoint')\n",
                encoding="utf-8",
            )
            execution.stages.append(Stage("train", [sys.executable, str(script)]))
            run = service.submit(execution)
            wait_for(service, run["id"], "prepared")
            ids.append(run["id"])
    finally:
        service.close()
    paused = RunService(state, device_path=device, autostart=False)
    for run_id in ids:
        paused.enqueue(run_id)
    paused.reorder(list(reversed(ids)))
    assert [run["id"] for run in paused.queue()] == list(reversed(ids))
    paused.cancel(ids[1])
    paused.close()
    restarted = RunService(state, device_path=device)
    try:
        # Terminal status is published before the worker finishes releasing its GPU lease.
        wait_for(restarted, ids[0], "completed", device_released=True)
        assert restarted.get(ids[1])["status"] == "cancelled"
        assert not (tmp_path / "second/final.safetensors").exists()
        assert restarted.device.owner() is None
    finally:
        restarted.close()


def test_changed_training_source_blocks_execution_of_prepared_inputs(tmp_path: Path) -> None:
    service = RunService(tmp_path / "state", device_path=tmp_path / "gpu.sqlite", autostart=False, fixture_mode=True)
    execution = plan(tmp_path)
    git = shutil.which("git")
    assert git
    for arguments in [
        ["init", "--quiet"],
        ["add", "."],
        [
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@localhost",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "--quiet",
            "-m",
            "fixture",
        ],
    ]:
        subprocess.run([git, "-C", str(execution.directory), *arguments], check=True, capture_output=True)
    execution.provenance["checkout"] = checkout_identity(execution.directory)
    run = service.submit(execution)
    (execution.directory / "stage.py").write_text("print('changed source')", encoding="utf-8")
    service.start_worker()
    try:
        failed = wait_for(service, run["id"], "failed")
        assert "checkout changed" in failed["error"]
        assert not (execution.directory / "logs" / "latent_cache.log").exists()
    finally:
        service.close()


def test_force_stop_requires_confirmation_and_releases_only_the_owned_worker(tmp_path: Path) -> None:
    service = RunService(tmp_path / "state", device_path=tmp_path / "gpu.sqlite")
    try:
        execution = plan(tmp_path)
        execution.stages.append(
            Stage("train", [sys.executable, "-c", "import time;print('training',flush=True);time.sleep(30)"])
        )
        run = service.submit(execution)
        wait_for(service, run["id"], "prepared")
        service.start(run["id"])
        wait_for(service, run["id"], "training")
        wait_for_training_worker(service, run["id"])
        with pytest.raises(ValueError, match="confirm"):
            service.stop(run["id"], force=True)
        service.stop(run["id"], force=True, confirmed=True)
        stopped = wait_for(service, run["id"], "stopped", device_released=True)
        assert stopped["stop_kind"] == "force"
        assert stopped["execution_started"] <= stopped["finished"]
        assert next(stage for stage in stopped["stages"] if stage["name"] == "train")["status"] == "stopped"
        assert service.device.owner() is None
    finally:
        service.close()


def test_graceful_stop_waits_for_descendants_still_exiting_after_the_launcher(tmp_path: Path) -> None:
    service = RunService(tmp_path / "state", device_path=tmp_path / "gpu.sqlite", descendant_grace=10)
    try:
        execution = plan(tmp_path)
        work = Path(execution.settings.checkout)
        # Both ignore console breaks so the test controls exit order: the launcher exits first,
        # and its child (like the Python child behind a venv launcher) finishes a second later.
        ignore = "import signal;signal.signal(getattr(signal,'SIGBREAK',signal.SIGINT),signal.SIG_IGN)\n"
        child = (
            ignore + "import pathlib,time\npathlib.Path('child-ready').write_text('ready',encoding='utf-8')\n"
            "while not pathlib.Path('release').exists(): time.sleep(.02)\ntime.sleep(1)\n"
        )
        (work / "child.py").write_text(child, encoding="utf-8")
        (work / "launcher.py").write_text(
            ignore + "import pathlib,subprocess,sys,time\n"
            "subprocess.Popen([sys.executable,'child.py'])\n"
            "print('training',flush=True)\n"
            "while not pathlib.Path('release').exists(): time.sleep(.02)\n",
            encoding="utf-8",
        )
        execution.stages.append(Stage("train", [sys.executable, str(work / "launcher.py")]))
        run = service.submit(execution)
        wait_for(service, run["id"], "prepared")
        service.start(run["id"])
        wait_for(service, run["id"], "training")
        wait_for_training_worker(service, run["id"], work / "child-ready")
        service.stop(run["id"])
        (work / "release").write_text("", encoding="utf-8")
        stopped = wait_for(service, run["id"], "stopped", device_released=True)
        assert stopped["stop_kind"] == "graceful"
        assert stopped["execution_started"] <= stopped["finished"]
        assert stopped["processes"] == []
        assert next(stage for stage in stopped["stages"] if stage["name"] == "train")["status"] == "stopped"
    finally:
        from musubi_gui.processes import terminate_owned

        terminate_owned(service.get(run["id"]).get("processes", []), force=True)
        service.close()


@pytest.mark.parametrize("family", ["wan", "h3"])
def test_final_save_at_a_checkpoint_interval_is_stored_once(tmp_path: Path, family: str) -> None:
    # The fixture job trains two steps with a checkpoint interval of one and saved state on.
    fixture = acceptance_workspace(tmp_path)
    service = RunService(Path(fixture["state"]), fixture_mode=True, device_path=tmp_path / "gpu.sqlite")
    try:
        job = next(job for job in fixture["jobs"] if job["family"] == family)
        run = service.prepare(job["id"])
        wait_for(service, run["id"], "prepared")
        service.start(run["id"])
        completed = wait_for(service, run["id"], "completed")
        train = next(stage["args"] for stage in completed["stages"] if stage["name"] == "train")
        name = train[train.index("--output_name") + 1]
        from musubi_gui.run_paths import job_folder

        assert name == f"{job_folder(job['name'])}-r1"
        assert job["id"] not in name
        assert Path(completed["cache"]).name.startswith(job_folder(job["name"]) + "-")
        directory = Path(completed["directory"])
        assert sorted(path.name for path in directory.iterdir() if path.is_file()) == [
            f"{name}-step00000001.safetensors",
            f"{name}.safetensors",
        ]
        assert sorted(path.name for path in (directory / "state").iterdir()) == [
            f"{name}-state",
            f"{name}-step00000001-state",
        ]
        assert completed["removed_duplicates"] == [f"{name}-step00000002.safetensors", f"{name}-step00000002-state"]
        assert sorted(Path(file).name for file in completed["checkpoints"]) == [
            f"{name}-step00000001.safetensors",
            f"{name}.safetensors",
        ]
        assert "Removed duplicate" in service.logs(run["id"])
        states = {state["name"]: state for state in service.saved_states(run["id"])}
        assert states[f"{name}-state"]["valid"] and states[f"{name}-state"]["optimizer_step"] == 2
        assert states[f"{name}-step00000001-state"]["optimizer_step"] == 1
    finally:
        service.close()


def test_saved_optimizer_state_restores_as_a_new_segment_and_rejects_tampering(tmp_path: Path) -> None:
    fixture = acceptance_workspace(tmp_path)
    service = RunService(Path(fixture["state"]), fixture_mode=True, device_path=tmp_path / "gpu.sqlite")
    try:
        run = service.prepare(fixture["jobs"][0]["id"])
        wait_for(service, run["id"], "prepared")
        service.start(run["id"])
        wait_for(service, run["id"], "completed")
        states = service.saved_states(run["id"])
        assert states[0]["valid"]
        assert states[0]["optimizer_step"] == 2
        with pytest.raises(ValueError, match="confirm"):
            service.restore_state(run["id"], states[0]["id"], states[0]["resume_step"] + 1)
        restored = service.restore_state(run["id"], states[0]["id"], states[0]["resume_step"] + 1, confirmed=True)
        assert restored["execution_started"] is None
        # Training results of the original run are not the new segment's.
        assert service.get(run["id"])["removed_duplicates"]
        assert "removed_duplicates" not in restored and "checkpoints" not in restored
        resumed = wait_for(service, restored["id"], "completed")
        assert resumed["execution_started"] > service.get(run["id"])["execution_started"]
        assert service.saved_states(restored["id"])[0]["optimizer_step"] == 3
        assert service.get(restored["id"])["resume_of"] == run["id"]
        segment = service.get(restored["id"])["segment"]
        # Step numbering continues from the saved step to the requested total.
        assert (segment["step_offset"], segment["target_steps"], segment["counter_resets"]) == (2, 3, False)
        state_path = Path(states[0]["path"])
        moved = state_path.rename(tmp_path / "discarded-state")
        remaining = service.saved_states(run["id"])
        assert [(save["optimizer_step"], save["valid"]) for save in remaining] == [(1, True)]
        surviving = service.saved_states(restored["id"])[0]
        third = service.restore_state(restored["id"], surviving["id"], 4, confirmed=True)
        wait_for(service, third["id"], "completed")
        command = next(stage["args"] for stage in third["stages"] if stage["name"] == "train")
        assert command.count("--resume") == 1 and str(state_path) not in command
        moved.rename(state_path)
        (state_path / "optimizer.bin").write_bytes(b"incomplete")
        with pytest.raises(ValueError, match="changed|incomplete"):
            service.restore_state(run["id"], states[0]["id"], states[0]["resume_step"] + 1, confirmed=True)
    finally:
        service.close()
