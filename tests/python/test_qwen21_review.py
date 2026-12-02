"""Review of Qwen-Image 2.1 Jobs: image datasets only, 32-pixel geometry, single frames and estimates."""

import tomllib
from pathlib import Path
from typing import Any

import pytest
from helpers import acceptance_workspace

from musubi_gui.disk_estimate import estimate_disk
from musubi_gui.job_models import JobDataset, JobDraft, smoke_config
from musubi_gui.job_review import review_job
from musubi_gui.job_store import JobStore
from musubi_gui.settings import load_settings


@pytest.fixture
def workspace(tmp_path: Path) -> dict[str, Any]:
    return acceptance_workspace(tmp_path, qwen21=True)


def review(workspace: dict[str, Any], datasets: list[str] | None = None, **config: Any) -> dict[str, Any]:
    root = Path(workspace["state"])
    jobs = JobStore(root)
    job = jobs.get(next(item["id"] for item in workspace["jobs"] if item["family"] == "qwen21"))
    draft = JobDraft(
        name=job.name,
        family="qwen21",
        datasets=[JobDataset(dataset_id=identifier) for identifier in datasets] if datasets else job.datasets,
        config=job.config.model_copy(update=config),
    )
    return review_job(root, jobs.save(job.id, draft, job.revision), load_settings(root), fixture_mode=True)


def dataset_id(workspace: dict[str, Any], family: str) -> str:
    return str(next(item["dataset_id"] for item in workspace["jobs"] if item["family"] == family))


def test_the_smoke_job_reviews_cleanly(workspace: dict[str, Any]) -> None:
    result = review(workspace)
    assert result["valid"], result["errors"]
    assert result["effective_count"] == 2


def test_video_datasets_are_rejected_by_name(workspace: dict[str, Any]) -> None:
    images, videos = dataset_id(workspace, "qwen21"), dataset_id(workspace, "wan")
    result = review(workspace, [images, videos])
    errors = [error for error in result["errors"] if "still images only" in error]
    assert errors == [
        'Dataset "WAN acceptance": Qwen-Image 2.1 trains on still images only, and this dataset includes 1 video. '
        "Choose an image dataset or exclude its videos."
    ]
    target = result["error_targets"][result["errors"].index(errors[0])]
    assert target == {"field": f"dataset-{videos}"}


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({"width": 528}, "multiples of 32"),
        ({"sample_width": 528}, "multiples of 32"),
        ({"frames": 5}, "single images"),
        ({"sample_frames": 5}, "single images"),
        ({"blocks_to_swap": 32}, "between 0 and 31"),
        ({"block_swap_h2d_only": True}, "H2D-only"),
        ({"recipe": "guidance-loss"}, "text-to-image"),
        ({"components": {"h3_dit": "C:/x"}}, "component keys"),
    ],
)
def test_qwen21_rules_block_preparation(workspace: dict[str, Any], config: dict[str, Any], message: str) -> None:
    result = review(workspace, **config)
    assert not result["valid"]
    assert any(message in error for error in result["errors"]), result["errors"]


def test_dataset_resolution_overrides_use_the_32_pixel_step(workspace: dict[str, Any]) -> None:
    root = Path(workspace["state"])
    jobs = JobStore(root)
    job = jobs.get(next(item["id"] for item in workspace["jobs"] if item["family"] == "qwen21"))
    entry = job.datasets[0].model_copy(update={"resolution": (528, 512)})
    saved = jobs.save(job.id, JobDraft(name=job.name, family="qwen21", datasets=[entry], config=job.config), 1)
    result = review_job(root, saved, load_settings(root), fixture_mode=True)
    assert any("resolution width must be at least 64 and a multiple of 32" in error for error in result["errors"])


def test_disk_estimate_counts_png_samples_and_qwen_latents() -> None:
    config = smoke_config("qwen21").model_copy(update={"width": 1024, "height": 1024, "sample_enabled": True})
    estimate = estimate_disk("qwen21", config, [{"kind": "image"}], media_bytes=0)
    assert estimate["samples"] == 4 * 1024 * 1024 + 4096
    assert estimate["caches"] >= 2 * 64 * 64 * 64
    previews = estimate_disk("qwen21", config.model_copy(update={"preview_every": 1, "steps": 2}), [], media_bytes=0)
    assert previews["samples"] == 3 * (4 * 1024 * 1024 + 4096)


def shape_warnings(result: dict[str, Any]) -> list[str]:
    return [warning for warning in result["warnings"] if "different shape" in warning]


def test_reshaped_images_recommend_bucketing_not_the_h3_cropping_advice(workspace: dict[str, Any]) -> None:
    [message] = shape_warnings(review(workspace, width=1024, height=768, enable_bucket=False))
    assert "crops the overflow from the centre" in message
    assert "Enable bucketing with no upscaling to keep the whole image" in message
    assert "H3" not in message and "crop or resize them" not in message
    assert shape_warnings(review(workspace, width=1024, height=768, enable_bucket=True)) == []


def test_bucketing_composes_with_32_pixel_geometry_and_resolution_overrides(workspace: dict[str, Any]) -> None:
    root = Path(workspace["state"])
    jobs = JobStore(root)
    job = jobs.get(next(item["id"] for item in workspace["jobs"] if item["family"] == "qwen21"))
    entry = job.datasets[0].model_copy(update={"resolution": (832, 1248)})
    config = job.config.model_copy(update={"enable_bucket": True, "bucket_no_upscale": True})
    saved = jobs.save(job.id, JobDraft(name=job.name, family="qwen21", datasets=[entry], config=config), 1)
    result = review_job(root, saved, load_settings(root), fixture_mode=True)
    assert result["valid"], result["errors"]
    assert shape_warnings(result) == []
    native = tomllib.loads(result["dataset_toml"])
    assert (native["general"]["enable_bucket"], native["general"]["bucket_no_upscale"]) == (True, True)
    assert native["datasets"][0]["resolution"] == [832, 1248]
