import type { CurrentTraining } from './currentTraining';
import { JobSection } from './JobSection';
import { focusField, type JobFields } from './jobFields';
import type { Job, SetConfig, TrainingOptions } from './jobTypes';
import type { JobMedia } from './jobMedia';
import { JobTrainingControls } from './JobSettings';

export function JobEssentials({
  job,
  current,
  busy,
  fields,
  media,
  config,
  trainingOptions,
}: {
  job: Job;
  current: CurrentTraining;
  busy: boolean;
  fields: JobFields;
  media: JobMedia;
  config: SetConfig;
  trainingOptions: TrainingOptions;
}) {
  const choices: { field: string; message: string }[] = [];
  if (!job.name.trim())
    choices.push({ field: 'name', message: 'Enter a job name' });
  if (!job.datasets.length)
    choices.push({
      field: 'dataset_id',
      message: 'Select at least one dataset',
    });
  if (fields.problems.steps)
    choices.push({
      field: 'steps',
      message: 'Enter a valid training step count',
    });
  if (
    (job.config.sample_enabled || job.config.preview_every > 0) &&
    !job.config.sample_prompt.trim()
  )
    choices.push({
      field: 'sample_prompt',
      message:
        job.config.preview_every > 0
          ? 'Enter a sample prompt or turn off sampling and previews'
          : 'Enter a sample prompt or turn off the final sample',
    });
  return (
    <JobSection className="panel" id="job-section-essentials">
      <h2>Training</h2>
      <section aria-label="Required choices">
        {choices.length ? (
          <>
            <h3>Before review</h3>
            <ul>
              {choices.map(({ field, message }) => (
                <li key={field}>
                  <button
                    className="error-link"
                    disabled={busy}
                    onClick={() => focusField(field)}
                  >
                    {message}
                  </button>
                </li>
              ))}
            </ul>
          </>
        ) : (
          <p>Required choices are complete.</p>
        )}
        <p className="hint">
          Review checks model files, media and all saved settings before
          preparation.
        </p>
      </section>
      <p className="hint">
        Current recipe settings: {job.config.width} × {job.config.height} ·{' '}
        {media.imageOnly
          ? '1 frame per training image'
          : `${job.config.frames} frames per video window`}{' '}
        · LoRA rank {job.config.rank}. New jobs start from the measured
        target-PC defaults.
      </p>
      {media.imageOnly && (
        <p className="hint">
          Images train as single frames.{' '}
          {job.family === 'h3'
            ? 'H3 image training is experimental; using the result for video is unvalidated.'
            : job.family === 'flux2'
              ? 'FLUX.2 [dev] image training is experimental. Mistral encodes captions on the CPU and used about 46 GiB of RAM on the target PC.'
              : job.family === 'qwen21'
                ? 'Qwen-Image 2.1 trains on images only; upstream marks it experimental.'
                : 'You can add a video dataset to train on images and videos together.'}
        </p>
      )}
      {fields.number(
        // A total, not an increment: Start resumes a stopped training until this step.
        !current.resume
          ? 'Training steps'
          : current.resume.saved_step === null
            ? 'Training steps (total)'
            : `Training steps (total; training is at step ${current.resume.saved_step})`,
        'steps',
        job.config.recipe === 'alternating'
          ? job.config.wan_steps_per_expert === false
            ? 'Legacy budget: total optimizer updates across both experts.'
            : 'Steps for each expert: 1,000 trains low and high to 1,000 each (2,000 optimizer updates).'
          : undefined,
      )}
      <JobTrainingControls
        job={job}
        busy={busy}
        fields={fields}
        config={config}
        trainingOptions={trainingOptions}
      />
    </JobSection>
  );
}
