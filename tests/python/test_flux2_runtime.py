import hashlib
from pathlib import Path

import pytest

from musubi_gui import flux2_processor as processor
from musubi_gui.acceptance_worker import tensor
from musubi_gui.disk_estimate import estimate_disk
from musubi_gui.flux2 import FIRST_SHARD, text_shards
from musubi_gui.job_models import smoke_config
from musubi_gui.snapshots import component_identity, verify_inputs


def test_processor_seeds_only_verified_files_and_survives_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setattr(processor, "FILES", {"tokenizer.json": hashlib.sha256(b"verified").hexdigest()})
    source = processor.source()
    source.mkdir(parents=True)
    file = source / "tokenizer.json"
    file.write_bytes(b"wrong")
    cache = tmp_path / "run"
    with pytest.raises(ValueError, match="Mistral processor"):
        processor.seed_run(cache)
    file.write_bytes(b"verified")
    (source / "unrelated").touch()
    processor.seed_run(cache)
    repo = cache / "huggingface/hub" / processor.REPOSITORY
    assert (repo / "refs/main").read_text() == processor.REVISION
    target = repo / "snapshots" / processor.REVISION
    assert [p.name for p in target.iterdir()] == ["tokenizer.json"]
    file.unlink()
    processor.seed_run(cache)
    (target / "tokenizer.json").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="Mistral processor"):
        processor.seed_run(cache)


def test_replacing_last_shard_invalidates_frozen_inputs(tmp_path: Path) -> None:
    first = tmp_path / FIRST_SHARD
    shards = text_shards(first)
    for shard in shards:
        tensor(shard)
    identity = component_identity("flux2_text", str(first))
    run = {"provenance": {"models": {"flux2_text": identity}}}
    verify_inputs(run)
    tensor(shards[-1], changed="yes")
    assert component_identity("flux2_text", str(first)) != identity
    with pytest.raises(ValueError, match="model component changed"):
        verify_inputs(run)


def test_flux_disk_budget_includes_large_caption_embeddings_and_png_previews() -> None:
    config = smoke_config("flux2").model_copy(update={"preview_every": 2, "save_precision": "fp32"})
    estimate = estimate_disk("flux2", config, [{"kind": "image"}], media_bytes=0)
    assert estimate["caches"] >= 15_728_896 + 524_488
    assert estimate["checkpoints"] >= 195_093_976 * estimate["saves"]
    assert estimate["samples"] == 3 * (4 * 512 * 512 + 4096)
