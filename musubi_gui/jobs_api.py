"""Same-origin job operations; models, storage, validation and Review live in the musubi_gui.job_* modules."""

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict

from musubi_gui.families import Family
from musubi_gui.job_models import (
    Conversion,
    Job,
    JobConfig,
    JobDraft,
    JobExport,
    NamedPreset,
    Preset,
    PresetSelection,
    as_draft,
    default_config,
    export_draft,
)
from musubi_gui.job_review import review_job
from musubi_gui.job_stages import effective_settings
from musubi_gui.job_store import JobStore
from musubi_gui.resume_compat import current_training, job_training, resume_review
from musubi_gui.resume_refresh import inspect_refresh
from musubi_gui.run_store import RunStore
from musubi_gui.settings import training_settings
from musubi_gui.snapshots import reviewed_identity
from musubi_gui.training_options import optimizer_options


class JobUpdate(JobDraft):
    revision: int


class DeleteJob(BaseModel):
    model_config = ConfigDict(extra="forbid")

    confirmed: bool = False


@contextmanager
def job_errors() -> Iterator[None]:
    try:
        yield
    except FileNotFoundError as error:
        raise HTTPException(404, str(error)) from error
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    except (OSError, sqlite3.Error) as error:
        raise HTTPException(
            500, "Job storage could not be accessed. Check permissions/free disk; your edits remain here."
        ) from error


def jobs_router(root: Path, *, fixture_mode: bool = False) -> APIRouter:
    router = APIRouter(prefix="/api/jobs")
    store = JobStore(root)

    @router.get("/training-options")
    def get_training_options() -> dict[str, Any]:
        return optimizer_options(training_settings(root, fixture_mode=fixture_mode), fixture_mode=fixture_mode)

    @router.get("")
    def get_jobs() -> list[Job]:
        with job_errors():
            return store.list()

    @router.get("/archived")
    def get_archived() -> list[Job]:
        with job_errors():
            return store.archived()

    @router.get("/summaries")
    def get_summaries() -> list[dict[str, Any]]:
        with job_errors():
            return store.summaries()

    @router.get("/defaults/{family}")
    def get_defaults(family: Family) -> JobConfig:
        return default_config(family)

    @router.get("/presets")
    def get_presets() -> list[Preset]:
        with job_errors():
            return store.presets()

    @router.post("/import")
    def import_job(value: JobExport) -> Job:
        with job_errors():
            return store.create(export_draft(value.draft).draft)

    @router.post("")
    def create_job(draft: JobDraft) -> Job:
        with job_errors():
            return store.create(draft)

    @router.get("/{job_id}")
    def get_job(job_id: str) -> Job:
        with job_errors():
            return store.get(job_id)

    @router.get("/{job_id}/revisions/{revision}")
    def get_revision(job_id: str, revision: int) -> Job:
        with job_errors():
            return store.get(job_id, revision)

    @router.get("/{job_id}/export")
    def export_job(job_id: str) -> JobExport:
        with job_errors():
            return export_draft(as_draft(store.get(job_id)))

    @router.post("/{job_id}/duplicate")
    def duplicate_job(job_id: str) -> Job:
        with job_errors():
            draft = as_draft(store.get(job_id))
            return store.create(draft.model_copy(update={"name": draft.name + " copy"}))

    @router.post("/{job_id}/archive")
    def archive_job(job_id: str) -> Job:
        with job_errors():
            return store.archive_job(job_id)

    @router.post("/{job_id}/restore")
    def restore_job(job_id: str) -> Job:
        with job_errors():
            return store.restore_job(job_id)

    @router.get("/{job_id}/delete-preview")
    def delete_preview(job_id: str) -> dict[str, Any]:
        with job_errors():
            return store.deletion_preview(job_id)

    @router.post("/{job_id}/delete")
    def delete_job(job_id: str, request: DeleteJob) -> dict[str, Any]:
        with job_errors():
            if not request.confirmed:
                raise ValueError("Explicit confirmation is required to permanently delete a job.")
            store.delete_job(job_id)
            return {"deleted": True, "id": job_id}

    @router.post("/{job_id}/presets")
    def post_preset(job_id: str, value: NamedPreset) -> Preset:
        with job_errors():
            return store.create_preset(job_id, value.name)

    @router.post("/{job_id}/apply-preset")
    def apply_preset(job_id: str, selection: PresetSelection) -> Job:
        with job_errors():
            return store.apply_preset(job_id, selection)

    @router.post("/{job_id}/convert")
    def convert_job(job_id: str, conversion: Conversion) -> dict[str, Any] | Job:
        with job_errors():
            return store.convert(job_id, conversion)

    @router.put("/{job_id}")
    def put_job(job_id: str, update: JobUpdate) -> Job:
        with job_errors():
            return store.save(job_id, JobDraft(**update.model_dump(exclude={"revision"})), update.revision)

    @router.get("/{job_id}/training")
    def get_training(job_id: str) -> dict[str, Any]:
        """The Job's current training and what Start would resume, for the Job page."""
        with job_errors():
            store.get(job_id)
            return job_training(RunStore(root).list(), job_id)

    @router.post("/{job_id}/review")
    def review(job_id: str) -> dict[str, Any]:
        with job_errors():
            job = store.get(job_id)
            settings = effective_settings(job, training_settings(root, fixture_mode=fixture_mode))
            result = review_job(root, job, settings, fixture_mode=fixture_mode)
            runs = RunStore(root).list()
            chain = current_training(runs, job_id)
            if chain and chain.latest["status"] == "completed":
                run = chain.latest
                matches = False
                if result["valid"] and run["job"]["revision"] == job.revision:
                    inputs = reviewed_identity(root, job, settings, result, fixture_mode=fixture_mode)
                    matches = inputs.matches_run(run)
                result["completed_training"] = {"run_id": run["id"], "matches_inputs": matches}
            result["resume_compatibility"] = resume_review(
                runs,
                job.model_dump(),
                refresh=lambda run: inspect_refresh(root, run, job, fixture_mode=fixture_mode),
            )
            return result

    return router
