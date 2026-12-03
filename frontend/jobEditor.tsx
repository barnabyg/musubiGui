import { useEffect, useEffectEvent, useMemo, useRef, useState } from 'react';
import { confirmDialog } from './ConfirmDialog';
import { apiClient } from './api';
import { type CaptionSession, useJobCaptionState } from './captionSession';
import {
  hasActiveWork,
  hasEndedTraining,
  type JobTrainingInfo,
  useCurrentTraining,
} from './currentTraining';
import { jobFields } from './jobFields';
import { jobMedia } from './jobMedia';
import { type Family, familyNames } from './families';
import type {
  ConversionPreview,
  DatasetOption,
  Job,
  JobConfig,
  PreparedRun,
  Preset,
  Review,
  TrainingOptions,
} from './jobTypes';
import type { JobSummary } from './JobTable';
import { plural } from './labels';
import type { ResumeCompatibility } from './ResumeCompatibility';
import {
  ResumeRefusal,
  checkResume,
  confirmResume,
  resumeBody,
  resumeNeedsConfirmation,
} from './resumeFlow';
import { refreshRunHistory } from './runHistory';
import type { Run } from './runTypes';

export type JobsProps = {
  captions: CaptionSession[];
  selectedId?: string;
  reviewOnOpen?: boolean;
  onSelect?: (id?: string, replace?: boolean) => void;
  onRun?: (id: string) => void;
  onDirtyChange?: (dirty: boolean) => void;
};

const request = apiClient('Check the entered values and retry.');

// All of the Jobs screen's state, and everything it does to a job.
export function useJobEditor({
  captions,
  selectedId,
  reviewOnOpen,
  onSelect,
  onRun,
  onDirtyChange,
}: JobsProps) {
  const [jobs, setJobs] = useState<Job[]>([]);
  const [archived, setArchived] = useState<Job[]>([]);
  const [summaries, setSummaries] = useState<JobSummary[]>([]);
  const nameField = useRef<HTMLInputElement>(null);
  const focusName = useRef(false);
  const [datasets, setDatasets] = useState<DatasetOption[]>([]);
  const [models, setModels] = useState<Record<string, string>>({});
  const [modelRoots, setModelRoots] = useState<string[]>([]);
  const [trainingOptions, setTrainingOptions] = useState<TrainingOptions>({
    optimizers: ['AdamW'],
    reason: 'Checking optimizer availability…',
  });
  const [job, setJob] = useState<Job | null>(null);
  const datasetsInJob = job?.datasets;
  const jobCaptions = useMemo(
    () =>
      captions.filter((session) =>
        datasetsInJob?.some(
          ({ dataset_id }) => dataset_id === session.datasetId,
        ),
      ),
    [captions, datasetsInJob],
  );
  const captionState = useJobCaptionState(jobCaptions);
  const [dirty, setDirty] = useState(false);
  // Busy until the initial load lands, so it cannot replace drafts created meanwhile.
  const [loading, setLoading] = useState(true);
  const [loadAttempt, setLoadAttempt] = useState(0);
  const [loadError, setLoadError] = useState('');
  const [working, setBusy] = useState(false);
  const busy = loading || working || !!loadError;
  const [status, setStatus] = useState('Loading jobs…');
  const [error, setError] = useState('');
  const [reviewResult, setReview] = useState<Review | null>(null);
  const review =
    job &&
    reviewResult?.job_id === job.id &&
    reviewResult.revision === job.revision
      ? reviewResult
      : null;
  const reviewRequest = useRef(0);
  useEffect(() => {
    // Browser history can switch jobs while the server is inspecting media.
    return () => {
      reviewRequest.current += 1;
    };
  }, [selectedId]);
  const [presets, setPresets] = useState<Preset[]>([]);
  const [presetName, setPresetName] = useState('');
  const [presetId, setPresetId] = useState('');
  const [transfer, setTransfer] = useState('');
  const [transferOpen, setTransferOpen] = useState(false);
  const [existingRun, setExistingRun] = useState<PreparedRun | null>(null);
  const current = useCurrentTraining(job?.id);

  useEffect(() => {
    const controller = new AbortController();
    let retry: number | undefined;
    const read = <T,>(path: string) =>
      request<T>(path, 'GET', undefined, controller.signal);
    void Promise.all([
      read<Job[]>('/api/jobs'),
      read<DatasetOption[]>('/api/datasets'),
      read<{ models: Record<string, string>; model_roots: string[] }>(
        '/api/settings',
      ),
      read<Preset[]>('/api/jobs/presets'),
      read<Job[]>('/api/jobs/archived'),
      read<JobSummary[]>('/api/jobs/summaries'),
    ])
      .then(([items, library, settings, savedPresets, hidden, info]) => {
        if (controller.signal.aborted) return;
        setJobs(items);
        setSummaries(info);
        setArchived(hidden);
        setDatasets(library);
        setModels(settings.models);
        setModelRoots(settings.model_roots);
        setPresets(savedPresets);
        setStatus('Jobs loaded');
        setLoading(false);
      })
      .catch((reason: Error) => {
        if (controller.signal.aborted) return;
        if (loadAttempt === 0) {
          setStatus('Retrying jobs…');
          retry = window.setTimeout(() => setLoadAttempt(1), 1000);
        } else {
          setLoadError(reason.message);
          setStatus('Jobs could not be loaded');
          setLoading(false);
        }
      });
    return () => {
      controller.abort();
      window.clearTimeout(retry);
    };
  }, [loadAttempt]);
  useEffect(() => {
    let active = true;
    void request<TrainingOptions>('/api/jobs/training-options')
      .then((options) => {
        if (active) setTrainingOptions(options);
      })
      .catch(() => {
        if (active)
          setTrainingOptions({
            optimizers: ['AdamW'],
            reason:
              'Optimizer availability could not be checked. AdamW remains available.',
          });
      });
    return () => {
      active = false;
    };
  }, []);
  // Follows the URL: a link, refresh or browser history can name a job that isn't open here.
  const followRoute = useEffectEvent((items: Job[]) => {
    if (selectedId === job?.id) return;
    const found = items.find((item) => item.id === selectedId);
    if (found) {
      if (reviewOnOpen) {
        setJob(found);
        setDirty(false);
        onSelect?.(found.id, true);
        void perform(() => reviewSaved(found));
      } else select(found);
      return;
    }
    setJob(null);
    setDirty(false);
    setReview(null);
    if (selectedId) {
      onSelect?.(undefined, true);
      setStatus('That job is no longer in the job list.');
    }
  });
  useEffect(() => {
    if (loading) return;
    let stale = false;
    void request<Job[]>('/api/jobs')
      .then((items) => {
        if (!stale) followRoute(items);
      })
      .catch((reason: Error) => {
        if (!stale) setError(reason.message);
      });
    return () => {
      stale = true;
    };
  }, [selectedId, loading]);
  // A new draft's name is the first thing worth changing; the field is disabled until the request lands.
  useEffect(() => {
    if (focusName.current && !busy && nameField.current) {
      focusName.current = false;
      nameField.current.focus();
      nameField.current.select();
    }
  }, [busy, job?.id]);
  useEffect(() => {
    onDirtyChange?.(dirty);
  }, [dirty, onDirtyChange]);
  useEffect(() => {
    const protect = (event: BeforeUnloadEvent) => {
      if (dirty) event.preventDefault();
    };
    window.addEventListener('beforeunload', protect);
    return () => window.removeEventListener('beforeunload', protect);
  }, [dirty]);

  function retryLoad() {
    setLoading(true);
    setLoadError('');
    setStatus('Loading jobs…');
    setLoadAttempt((value) => value + 1);
  }
  async function reloadJobs() {
    const [items, info] = await Promise.all([
      request<Job[]>('/api/jobs'),
      request<JobSummary[]>('/api/jobs/summaries'),
    ]);
    setJobs(items);
    setSummaries(info);
    return items;
  }
  async function perform(action: () => Promise<void>) {
    setBusy(true);
    setError('');
    setExistingRun(null);
    try {
      await action();
    } catch (reason) {
      setError((reason as Error).message);
    } finally {
      setBusy(false);
    }
  }
  function confirmDiscard(next: string) {
    return confirmDialog({
      title: 'Discard unsaved job edits?',
      body: <p>Your unsaved changes to this job are lost if you {next}.</p>,
      confirmLabel: 'Discard edits',
      cancelLabel: 'Keep editing',
      danger: true,
    });
  }
  async function choose(value: Job) {
    if (dirty && !(await confirmDiscard('open another job'))) return;
    select(value);
  }
  async function back() {
    if (dirty && !(await confirmDiscard('return to jobs'))) return;
    setDirty(false);
    setReview(null);
    setTransferOpen(false);
    show(null);
  }
  function show(value: Job | null) {
    setJob(value);
    onSelect?.(value?.id);
  }
  function select(value: Job) {
    show(value);
    setDirty(false);
    setReview(null);
    setStatus(`Opened revision ${value.revision}`);
  }
  function edit(next: Job) {
    setJob(next);
    setDirty(true);
    setReview(null);
    setStatus('Unsaved draft');
  }
  function config<K extends keyof JobConfig>(key: K, value: JobConfig[K]) {
    if (job) edit({ ...job, config: { ...job.config, [key]: value } });
  }
  const media = jobMedia(job, datasets);
  const fields = jobFields(
    job,
    busy,
    review,
    config,
    !media.imageOnly,
    current.resume ? (current.info ?? null) : null,
  );
  async function create(family: Family) {
    if (dirty && !(await confirmDiscard('create a new draft'))) return;
    await perform(async () => {
      const taken = new Set(
        [...(await reloadJobs()), ...archived].map((item) => item.name),
      );
      const base = `New ${familyNames[family]} job`;
      let name = base;
      for (let number = 2; taken.has(name); number += 1)
        name = `${base} ${number}`;
      const created = await request<Job>('/api/jobs', 'POST', {
        name,
        family,
        config: await request<JobConfig>(`/api/jobs/defaults/${family}`),
      });
      await reloadJobs();
      show(created);
      setDirty(false);
      setReview(null);
      setStatus('Draft created');
      focusName.current = true;
    });
  }
  async function persist(draft: Job) {
    let saved: Job;
    try {
      saved = await request<Job>(`/api/jobs/${draft.id}`, 'PUT', {
        name: draft.name,
        family: draft.family,
        datasets: draft.datasets,
        config: draft.config,
        revision: draft.revision,
      });
    } catch (reason) {
      setStatus('Save failed — edits retained');
      throw reason;
    }
    show(saved);
    setDirty(false);
    setReview(null);
    setStatus(`Draft saved — revision ${saved.revision}`);
    await reloadJobs();
    return saved;
  }
  async function save() {
    if (!job) return;
    await perform(async () => {
      await persist(job);
    });
  }
  async function reviewSaved(current: Job) {
    const requestId = ++reviewRequest.current;
    const result = await request<Review>(
      `/api/jobs/${current.id}/review`,
      'POST',
      {},
    );
    if (requestId !== reviewRequest.current) return;
    if (result.revision !== current.revision) {
      // Display the exact saved draft that passed through review even if another save follows.
      const reviewedJob = await request<Job>(
        `/api/jobs/${current.id}/revisions/${result.revision}`,
      );
      await reloadJobs();
      if (requestId !== reviewRequest.current) return;
      select(reviewedJob);
    }
    setReview(result);
    setStatus(
      result.valid
        ? `Review passed for revision ${result.revision}`
        : `Review failed for revision ${result.revision}: ${plural(result.errors.length, 'error')}`,
    );
  }
  async function inspect() {
    if (!job) return;
    await perform(async () => {
      // A failed save throws here, so the review never describes something other than the edits on screen.
      const current = dirty ? await persist(job) : job;
      await reviewSaved(current);
    });
  }
  // Saves any caption edits in the Job's datasets first; false if one couldn't be saved.
  async function flushCaptions() {
    const saved = await Promise.all(
      jobCaptions.map((session) => session.flushAll()),
    );
    return !saved.includes(false);
  }
  async function prepareRun(reviewed: Review, start: boolean) {
    let run: PreparedRun;
    try {
      run = await request<PreparedRun>('/api/runs/prepare', 'POST', {
        job_id: reviewed.job_id,
        reviewed_revision: reviewed.revision,
        start,
      });
    } catch (reason) {
      setReview(null);
      setStatus('Preparation failed');
      throw reason;
    }
    // Prepare returns the matching unfinished or completed run instead of duplicating it.
    if (run.existing && !(start && run.status !== 'completed')) {
      setExistingRun(run);
      setStatus('Existing run returned');
      return;
    }
    if (!start) {
      setStatus('Preparation submitted');
      onRun?.(run.id);
      return;
    }
    // A started training opens its Run details; the Job page still follows it.
    await refreshRunHistory();
    setStatus('');
    onRun?.(run.id);
  }
  async function prepare() {
    if (!job || !review?.valid || dirty) return;
    await perform(async () => {
      if (await flushCaptions()) await prepareRun(review, false);
    });
  }
  // Start: resumes the Job's current training from its latest saved state when the reviewed
  // revision can take it; otherwise, after the user confirms, prepares a fresh training. The
  // previous training stays in Runs either way.
  async function start() {
    if (!job || !review?.valid || dirty) return;
    await perform(async () => {
      if (!(await flushCaptions())) return;
      const training = await request<JobTrainingInfo>(
        `/api/jobs/${job.id}/training`,
      );
      if (training.run_id && hasActiveWork(training.status)) {
        await refreshRunHistory();
        return;
      }
      const source = training.resume;
      if (source) {
        let check: ResumeCompatibility | undefined;
        let failure = '';
        setStatus('Checking saved states…');
        try {
          check = await checkResume(source.run_id, review.revision);
        } catch (reason) {
          failure = (reason as Error).message;
        }
        if (check?.compatible) {
          if (
            resumeNeedsConfirmation(check) &&
            !(await confirmResume(check, {
              title: `Resume training with revision ${check.revision}?`,
              confirmLabel: 'Resume training',
            }))
          ) {
            setStatus('Start cancelled');
            return;
          }
          const resumed = await request<Run>(
            `/api/runs/${source.run_id}/resume`,
            'POST',
            resumeBody(check),
          );
          await refreshRunHistory();
          current.reload();
          setStatus('');
          onRun?.(resumed.id);
          return;
        }
        const fresh = await confirmDialog({
          title: 'Start a fresh training?',
          body: (
            <>
              <p>
                The current training can’t resume from its saved state
                {check?.saved_step != null
                  ? ` at step ${check.saved_step}`
                  : ''}{' '}
                with revision {review.revision}.
              </p>
              <ResumeRefusal result={check} failure={failure} />
              <p>
                A fresh training starts again from step 0. The previous training
                stays in Runs.
              </p>
            </>
          ),
          confirmLabel: 'Start fresh',
          cancelLabel: 'Keep editing',
        });
        if (!fresh) {
          setStatus('Start cancelled');
          return;
        }
      } else if (hasEndedTraining(training.status)) {
        const fresh = await confirmDialog({
          title: 'Start a fresh training?',
          body: (
            <p>
              The previous training has no resumable saved state. This Run will
              start at step 0 with the reviewed inputs. The previous training
              stays in Runs.
            </p>
          ),
          confirmLabel: 'Start fresh',
          cancelLabel: 'Keep editing',
        });
        if (!fresh) {
          setStatus('Start cancelled');
          return;
        }
      }
      await prepareRun(review, true);
    });
  }
  async function duplicate() {
    if (!job || dirty) return;
    await perform(async () => {
      const copied = await request<Job>(
        `/api/jobs/${job.id}/duplicate`,
        'POST',
        {},
      );
      await reloadJobs();
      select(copied);
      setStatus('Independent copy created');
    });
  }
  async function refreshLibrary() {
    await reloadJobs();
    setArchived(await request<Job[]>('/api/jobs/archived'));
  }
  async function archive() {
    if (!job || dirty) return;
    await perform(async () => {
      await request<Job>(`/api/jobs/${job.id}/archive`, 'POST', {});
      await refreshLibrary();
      show(null);
      setReview(null);
      setStatus('Job archived');
    });
  }
  async function restore(id: string) {
    await perform(async () => {
      await request<Job>(`/api/jobs/${id}/restore`, 'POST', {});
      await refreshLibrary();
      setStatus('Job restored');
    });
  }
  async function deleteJob(target: Job) {
    await perform(async () => {
      const preview = await request<{ refusal: string | null }>(
        `/api/jobs/${target.id}/delete-preview`,
      );
      if (preview.refusal) throw new Error(preview.refusal);
      const confirmed = await confirmDialog({
        title: `Permanently delete job ${target.name}?`,
        body: (
          <p>
            This removes the job and its revision history, and can't be undone.
            Datasets and presets are not affected.
          </p>
        ),
        confirmLabel: 'Delete job',
        danger: true,
      });
      if (!confirmed) return;
      await request(`/api/jobs/${target.id}/delete`, 'POST', {
        confirmed: true,
      });
      await refreshLibrary();
      if (job?.id === target.id) {
        show(null);
        setReview(null);
      }
      setStatus('Job deleted');
    });
  }
  async function savePreset() {
    if (!job || dirty) return;
    await perform(async () => {
      await request(`/api/jobs/${job.id}/presets`, 'POST', {
        name: presetName,
      });
      setPresets(await request<Preset[]>('/api/jobs/presets'));
      setPresetName('');
      setStatus('Preset saved');
    });
  }
  async function applyPreset() {
    if (!job || dirty) return;
    await perform(async () => {
      const updated = await request<Job>(
        `/api/jobs/${job.id}/apply-preset`,
        'POST',
        { preset_id: presetId, revision: job.revision },
      );
      await reloadJobs();
      select(updated);
      setStatus('Preset applied as a new revision');
    });
  }
  async function convert(family: Family) {
    if (!job || dirty) return;
    const send = (confirmed: boolean) =>
      request<Job | ConversionPreview>(`/api/jobs/${job.id}/convert`, 'POST', {
        family,
        revision: job.revision,
        confirmed,
      });
    await perform(async () => {
      const preview = await send(false);
      if ('id' in preview) return;
      const accepted = await confirmDialog({
        title: 'Confirm model conversion',
        body: (
          <>
            <p>{preview.message}</p>
            <ul>
              {preview.changes.map((change) => (
                <li key={change.field}>
                  {change.field.replace(/_/g, ' ')}:{' '}
                  {JSON.stringify(change.before)} →{' '}
                  {JSON.stringify(change.after)}
                </li>
              ))}
            </ul>
          </>
        ),
        confirmLabel: 'Accept conversion',
        cancelLabel: 'Cancel conversion',
      });
      if (!accepted) return;
      const result = await send(true);
      if ('id' in result) {
        await reloadJobs();
        select(result);
        setStatus('Model conversion saved as a new revision');
      }
    });
  }
  async function exportConfiguration() {
    if (!job || dirty) return;
    await perform(async () => {
      const exported = await request<unknown>(`/api/jobs/${job.id}/export`);
      const text = JSON.stringify(exported, null, 2);
      setTransfer(text);
      const objectUrl = URL.createObjectURL(
        new Blob([text], { type: 'application/json' }),
      );
      const link = document.createElement('a');
      link.href = objectUrl;
      link.download = `musubi-job-${job.id}.json`;
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(objectUrl);
      setStatus(
        'Versioned configuration exported; recognised credentials redacted',
      );
    });
  }
  async function importConfiguration() {
    if (dirty && !(await confirmDiscard('import a configuration'))) return;
    await perform(async () => {
      const imported = await request<Job>(
        '/api/jobs/import',
        'POST',
        JSON.parse(transfer),
      );
      await reloadJobs();
      show(imported);
      setDirty(false);
      setReview(null);
      setStatus('Configuration imported as an independent draft');
    });
  }
  function prepareReason() {
    if (captionState && captionState !== 'pending')
      return 'Resolve the unsaved captions in this job’s datasets before preparing.';
    if (captionState === 'pending')
      return 'Waiting for caption saves in this job’s datasets.';
    if (dirty)
      return 'Choose Review configuration to save these edits and check them before preparing.';
    if (!review) return 'Choose Review configuration before preparing.';
    if (!review.valid) return 'Resolve the review errors before preparing.';
    return '';
  }
  return {
    loadError,
    retryLoad,
    jobs,
    archived,
    summaries,
    nameField,
    datasets,
    models,
    modelRoots,
    trainingOptions,
    job,
    dirty,
    busy,
    status,
    error,
    setError,
    review,
    presets,
    presetName,
    setPresetName,
    presetId,
    setPresetId,
    transfer,
    setTransfer,
    transferOpen,
    setTransferOpen,
    existingRun,
    fields,
    media,
    edit,
    config,
    choose,
    back,
    create,
    save,
    inspect,
    prepare,
    start,
    current,
    duplicate,
    archive,
    restore,
    deleteJob,
    savePreset,
    applyPreset,
    convert,
    exportConfiguration,
    importConfiguration,
    prepareReason: prepareReason(),
    failedCaption: captionState === 'pending' ? null : captionState,
  };
}
