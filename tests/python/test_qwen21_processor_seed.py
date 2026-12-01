"""The shared Qwen-Image 2.1 processor: published once, then seeded so Runs stay offline."""

import hashlib
import json
import os
from pathlib import Path

import pytest
from helpers import wait_for
from test_wan_tokenizer_seed import stage_plan

from musubi_gui import qwen21_processor
from musubi_gui.qwen21_processor import COMMIT, DISABLED, REPOSITORY, SUBFOLDER, publish_shared, seed_run
from musubi_gui.runs import ExecutionPlan, RunService

FILES = {"tokenizer.json": b"tokens", "preprocessor_config.json": b"{}"}


@pytest.fixture(autouse=True)
def pinned_files(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        qwen21_processor, "FILES", {name: hashlib.sha256(data).hexdigest() for name, data in FILES.items()}
    )


def processor_folder(folder: Path, files: dict[str, bytes] = FILES) -> None:
    folder.mkdir(parents=True)
    for name, data in files.items():
        (folder / name).write_bytes(data)


def downloaded_cache(cache: Path, files: dict[str, bytes] = FILES) -> None:
    """What a Run's Hugging Face cache holds after upstream downloaded the processor."""
    processor_folder(cache / "huggingface" / "hub" / REPOSITORY / "snapshots" / COMMIT / SUBFOLDER, files)


def test_a_verified_download_is_published_and_seeds_a_later_run(tmp_path: Path) -> None:
    shared = tmp_path / "shared"
    downloaded_cache(tmp_path / "first")
    assert publish_shared(tmp_path / "first", shared) is True
    later = tmp_path / "later"
    assert seed_run(shared, later) is True
    repository = later / "huggingface" / "hub" / REPOSITORY
    assert (repository / "refs" / "main").read_text(encoding="utf-8") == COMMIT
    assert (repository / "snapshots" / COMMIT / SUBFOLDER / "tokenizer.json").read_bytes() == b"tokens"
    # Offline, transformers treats the repository's missing config as a connection error.
    assert json.loads((repository / "snapshots" / COMMIT / SUBFOLDER / "config.json").read_text()) == {}


def test_the_processor_beside_the_model_download_seeds_the_first_run(tmp_path: Path) -> None:
    model = tmp_path / "models" / "qwen21"
    processor_folder(model / "processor")
    assert qwen21_processor.model_processor(str(model / "text_encoder")) == model / "processor"
    assert seed_run(tmp_path / "shared", tmp_path / "run", model / "processor") is True
    assert (tmp_path / "shared" / "tokenizer.json").read_bytes() == b"tokens"


def test_different_damaged_or_disabled_copies_do_not_seed(tmp_path: Path) -> None:
    shared = tmp_path / "shared"
    downloaded_cache(tmp_path / "changed", {**FILES, "tokenizer.json": b"changed upstream"})
    assert publish_shared(tmp_path / "changed", shared) is False
    assert seed_run(shared, tmp_path / "a", tmp_path / "missing") is False
    downloaded_cache(tmp_path / "first")
    publish_shared(tmp_path / "first", shared)
    (shared / "tokenizer.json").write_bytes(b"damaged")
    assert seed_run(shared, tmp_path / "b") is False
    publish_shared(tmp_path / "first", shared)
    (shared / DISABLED).touch()
    assert seed_run(shared, tmp_path / "c") is False
    assert not (tmp_path / "b" / "huggingface").exists()


def qwen21_plan(root: Path, name: str, text_encoder: str = "") -> ExecutionPlan:
    plan = stage_plan(root, name, family="qwen21")
    settings = plan.settings.model_copy(update={"models": {"qwen21_text": text_encoder}} if text_encoder else {})
    return ExecutionPlan(**{**plan.__dict__, "settings": settings})


def observed(service: RunService, plan: ExecutionPlan) -> dict:
    run = service.submit(plan)
    wait_for(service, run["id"], "prepared")
    return json.loads((plan.directory / "observed.json").read_text(encoding="utf-8"))


def test_a_qwen21_run_is_offline_once_the_processor_is_shared(tmp_path: Path) -> None:
    first = qwen21_plan(tmp_path, "first")
    downloaded_cache(first.cache)
    service = RunService(tmp_path / "state", device_path=tmp_path / "gpu.sqlite")
    try:
        assert observed(service, first)["offline"] is None
        seen = observed(service, qwen21_plan(tmp_path, "later"))
    finally:
        service.close()
    assert seen["offline"] == "1"
    assert seen["seeded"] == [os.path.join(REPOSITORY, "snapshots", COMMIT, SUBFOLDER, "tokenizer.json")]


def test_a_first_qwen21_run_seeds_from_the_model_download(tmp_path: Path) -> None:
    model = tmp_path / "models" / "qwen21"
    processor_folder(model / "processor")
    service = RunService(tmp_path / "state", device_path=tmp_path / "gpu.sqlite")
    try:
        seen = observed(service, qwen21_plan(tmp_path, "first", str(model / "text_encoder")))
    finally:
        service.close()
    assert seen["offline"] == "1"
