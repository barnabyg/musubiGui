import { HelpLink } from './Help';
import { JobSection } from './JobSection';
import { Fragment } from 'react';
import { focusField, type JobFields } from './jobFields';
import type { Job, Review } from './jobTypes';
import { plural } from './labels';
import { datasetItemRoute, formatRoute } from './route';
import { PreviewMemory } from './PreviewMemory';
import { ResumeChanges } from './ResumeCompatibility';
import { runStatus } from './runStatus';

function rateLabel(fps: number | null) {
  return fps === null ? 'unknown fps' : `${Number(fps.toPrecision(6))} fps`;
}
function sectionType(section: Review['sections'][number]) {
  if (section.kind === 'image') return 'Images';
  return section.fps === null ? 'Videos' : `Videos, ${rateLabel(section.fps)}`;
}
function sizeLabel(bytes: number) {
  return bytes >= 100_000_000
    ? `${(bytes / 1_000_000_000).toFixed(1)} GB`
    : `${(bytes / 1_000_000).toFixed(0)} MB`;
}

function diskVerdict(disk: Review['disk']) {
  const short = disk.volumes.filter((volume) => volume.shortfall > 0);
  if (short.length)
    return `Disk: ${short
      .map(
        (volume) => `${sizeLabel(volume.shortfall)} short on ${volume.volume}`,
      )
      .join(', ')}`;
  return disk.volumes.some((volume) => volume.free === null)
    ? 'Disk: free space unknown'
    : 'Disk: enough free space';
}

export function JobReview({
  job,
  review,
  reviewField,
  prepareReason,
}: {
  job: Job;
  review: Review;
  reviewField: JobFields['reviewField'];
  prepareReason: string;
}) {
  const frames = job.family === 'h3' ? job.config.frames : undefined;
  return (
    <JobSection
      id="job-section-review"

      className="panel job-review"
      aria-label="Configuration review"
    >
      <h2>Configuration review</h2>
      <div className={`review-verdict ${review.valid ? 'passed' : 'failed'}`}>
        <strong>
          {review.valid
            ? prepareReason
              ? 'Review passed.'
              : 'Review passed. Ready for preparation.'
            : `Review failed: resolve ${plural(review.errors.length, 'error')} before preparation.`}
        </strong>
        <span>
          Revision {review.revision} ·{' '}
          {plural(review.effective_count, 'included item')} ·{' '}
          {diskVerdict(review.disk)}
        </span>
      </div>
      {(['errors', 'warnings'] as const).map((level) => {
        const errors = level === 'errors';
        return (
          review[level].length > 0 && (
            <ul
              key={level}
              className={errors ? 'error' : undefined}
              aria-label={errors ? 'Review errors' : 'Review warnings'}
            >
              {review[level].map((message, index) => {
                const target = (
                  errors ? review.error_targets : review.warning_targets
                )[index];
                const field = errors && reviewField(message, index);
                return (
                  <li key={index}>
                    {target && 'dataset_id' in target ? (
                      <a
                        className="error-link"
                        href={datasetItemRoute(
                          target.dataset_id,
                          target.item_id,
                          target.view ?? 'preview',
                          job.id,
                          frames,
                        )}
                      >
                        {message}
                      </a>
                    ) : target && 'items' in target ? (
                      <>
                        {target.summary}:{' '}
                        {target.items.map((item, index) => (
                          <Fragment key={item.item_id}>
                            {index > 0 && ', '}
                            <a
                              className="error-link"
                              href={datasetItemRoute(
                                item.dataset_id,
                                item.item_id,
                                'preview',
                                job.id,
                                frames,
                              )}
                            >
                              {item.label}
                            </a>
                          </Fragment>
                        ))}
                        .
                      </>
                    ) : field ? (
                      <button
                        className="error-link"
                        onClick={() => focusField(field)}
                      >
                        {message}
                      </button>
                    ) : (
                      message
                    )}
                  </li>
                );
              })}
            </ul>
          )
        );
      })}
      <p>
        Datasets:{' '}
        {review.datasets.map((dataset) => dataset.name).join(', ') ||
          'None selected'}
      </p>
      {(job.config.sample_enabled || job.config.preview_every > 0) &&
        review.sample && (
          <p>
            Sample output: {review.sample.width} × {review.sample.height} ·{' '}
            {review.sample.frames} frames ·{' '}
            {review.sample.frames === 1
              ? 'image sample'
              : `${review.sample.fps} fps · ${Number(review.sample.duration.toFixed(6))} seconds`}
            .
          </p>
        )}
      {job.family === 'wan' &&
        job.config.recipe !== 'alternating' &&
        job.config.preview_every > 0 &&
        review.sample?.frames > 1 && (
          <p>
            Native preview: {review.sample.width} × {review.sample.height} ·{' '}
            {review.sample.native_preview_frames} frames · 24 fps ·{' '}
            {Number((review.sample.native_preview_frames / 24).toFixed(6))}{' '}
            seconds. Native previews use the pinned trainer's 24 fps frame grid.
          </p>
        )}
      {!job.config.sample_enabled && job.config.preview_every === 0 && (
        <p>Sample output: disabled.</p>
      )}
      {review.expert_schedule && (
        <section aria-label="Expert training schedule">
          <h3>Alternating expert schedule</h3>
          <p>
            Switch after at most {review.expert_schedule.interval} optimizer
            updates, low-noise first. Low-noise:{' '}
            {review.expert_schedule.counts.low} steps · High-noise:{' '}
            {review.expert_schedule.counts.high} steps ·{' '}
            {review.expert_schedule.phases.length} phases.
          </p>
          <p>
            Each expert keeps its own weights, optimizer, scheduler and RNG
            state. Musubi starts a fresh dataset pass at each switch; exact data
            position is not restored.
          </p>
          <details>
            <summary>Phase allocation</summary>
            <ol>
              {review.expert_schedule.phases.map((phase) => (
                <li key={phase.start}>
                  {phase.expert}-noise: {phase.steps} steps (overall{' '}
                  {phase.start + 1}–{phase.start + phase.steps})
                </li>
              ))}
            </ol>
          </details>
        </section>
      )}
      {review.resume_compatibility && (
        <section aria-label="Resume compatibility">
          <h3>Resume compatibility</h3>
          <p>
            Compared with the Job’s current training,{' '}
            <a
              href={formatRoute({
                screen: 'Runs',
                id: review.resume_compatibility.run_id,
              })}
            >
              Run {review.resume_compatibility.run_id?.slice(0, 8)}
            </a>{' '}
            (revision {review.resume_compatibility.frozen_revision},{' '}
            {runStatus(
              review.resume_compatibility.run_status ?? '',
            ).label.toLowerCase()}
            {review.resume_compatibility.saved_step === null
              ? '; inspect its saved states for the saved step'
              : `, saved at step ${review.resume_compatibility.saved_step}`}
            ).{' '}
            {review.resume_compatibility.compatible
              ? 'Its saved state can resume with this revision.'
              : 'Its saved state can’t resume with this revision. Starting fresh requires confirmation.'}
          </p>
          <ResumeChanges result={review.resume_compatibility} />
        </section>
      )}
      <details data-testid="disk-estimate">
        <summary>Estimated disk use</summary>
        {job.config.keep_checkpoints > 0 && (
          <p>
            Keep {job.config.keep_checkpoints} historical saves per expert, plus
            final results and protected restoration inputs. Disk estimates
            remain conservative: saves can accumulate between pruning checks,
            and protected saves may exceed the limit. Expected retained saves
            before protected exceptions: {review.disk.estimate.retained_saves}.
          </p>
        )}
        <ul>
          <li>
            Media snapshot: {sizeLabel(review.disk.estimate.media_snapshot)}
          </li>
          <li>Caches: {sizeLabel(review.disk.estimate.caches)}</li>
          <li>
            LoRA checkpoints: {sizeLabel(review.disk.estimate.checkpoints)} (
            {review.disk.estimate.saves} saves)
          </li>
          <li>Optimizer states: {sizeLabel(review.disk.estimate.states)}</li>
          <li>Samples: {sizeLabel(review.disk.estimate.samples)}</li>
        </ul>
        <ul>
          {review.disk.volumes.map((volume) => (
            <li key={volume.volume}>
              {volume.volume} ({volume.roots.join(', ')}): needs about{' '}
              {sizeLabel(volume.needed + volume.margin)} including a{' '}
              {sizeLabel(volume.margin)} margin,{' '}
              {volume.free === null
                ? 'free space unknown'
                : `${sizeLabel(volume.free)} free`}
              {volume.shortfall > 0 && `, ${sizeLabel(volume.shortfall)} short`}
            </li>
          ))}
        </ul>
      </details>
      {review.sections.length > 0 && (
        <div className="job-balance">
          <table aria-label="Training sections">
            <caption>Training sections</caption>
            <thead>
              <tr>
                <th scope="col">Dataset</th>
                <th scope="col">Type</th>
                <th scope="col">Resolution</th>
                <th scope="col">Items</th>
                <th scope="col">Repeats</th>
                <th scope="col">Samples per epoch</th>
                <th scope="col">Share of training</th>
              </tr>
            </thead>
            <tbody>
              {review.sections.map((section, index) => (
                <tr key={index}>
                  <th scope="row">{section.dataset}</th>
                  <td>{sectionType(section)}</td>
                  <td>{section.resolution.join(' × ')}</td>
                  <td>{section.items}</td>
                  <td>{section.repeats}</td>
                  <td>{section.samples}</td>
                  <td>{(section.share * 100).toFixed(1)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {job.family === 'h3' && review.audio_coverage.included > 0 && (
        <>
          <h3>Audio coverage</h3>
          <p>
            {review.audio_coverage.supervised} supervised /{' '}
            {review.audio_coverage.included} included;{' '}
            {review.audio_coverage.missing} without audio.
          </p>
        </>
      )}
      <details>
        <summary>Configuration details</summary>
        {job.family === 'h3' && review.audio_coverage.included > 0 && (
          <details>
            <summary>Per-item audio diagnostics</summary>
            <pre>{JSON.stringify(review.audio_coverage.items, null, 2)}</pre>
          </details>
        )}
        <PreviewMemory stages={review.stages} />
        <p>Optimizer: {review.optimizer}</p>
        <p>LoRA save precision: {job.config.save_precision.toUpperCase()}</p>
        <p>
          Timestep strategy: {review.timestep_sampling}
          {Object.entries(review.timestep_parameters).map(([key, value]) => (
            <span key={key}>
              {' '}
              · {key === 'sigmoid_scale' ? 'Sigmoid scale' : 'Flow shift'}:{' '}
              {value}
            </span>
          ))}
        </p>
        <p>
          {review.timestep_range_policy === 'original'
            ? 'Original recipe: preserve the distribution within each expert’s range.'
            : review.timestep_range_policy === 'bounded'
              ? 'The selected distribution is scaled into each expert’s range, keeping every draw inside it.'
              : 'H3 shares one uniform base draw between video and audio.'}
        </p>
        <section aria-label="Cache preparation policy">
          <h3>Caching</h3>
          <p>
            Latents:{' '}
            {review.cache_policy.latent_cache === 'rebuild'
              ? 'Rebuild cache'
              : 'Reuse compatible cache'}
            . Text embeddings:{' '}
            {review.cache_policy.text_cache === 'rebuild'
              ? 'Rebuild cache'
              : 'Reuse compatible cache'}
            .
          </p>
          <p className="hint">
            <HelpLink topic="Cache reuse" />
          </p>
        </section>
        {review.video_windows.items.length > 0 && (
          <div data-testid="video-windows">
            <h3>Cached video windows</h3>
            <p>
              {review.video_windows.total} cached video windows from{' '}
              {review.video_windows.items.length} videos (
              {job.config.frame_extraction}).
            </p>
            <ul>
              {review.video_windows.items.map((item) => (
                <li key={item.id}>
                  {item.name}: {rateLabel(item.source_fps)},{' '}
                  {item.source_frames ?? '?'}
                  {item.resampled_frames !== item.source_frames &&
                    ` → ${item.resampled_frames ?? '?'}`}{' '}
                  frames · {item.windows ?? '?'} windows
                </li>
              ))}
            </ul>
          </div>
        )}

        <h3>Resolved paths</h3>
        <p>
          The Run/output folder uses the Job name. A unique suffix is allocated
          when preparing.
        </p>
        <pre>
          {JSON.stringify({ ...review.paths, models: review.models }, null, 2)}
        </pre>
        {Object.keys(review.model_provenance).length > 0 && (
          <details>
            <summary>Model precision and conversion provenance</summary>
            <pre>{JSON.stringify(review.model_provenance, null, 2)}</pre>
          </details>
        )}
        <h3>Native dataset TOML</h3>
        <pre data-testid="dataset-toml">{review.dataset_toml}</pre>
        <p>
          These paths are a preview. Preparing creates the Run's own folder and
          records the exact arguments it runs with.
        </p>
        {review.stages.map((stage, index) => (
          <details key={index}>
            <summary>{stage.name} arguments</summary>
            <pre>{JSON.stringify(stage.args, null, 2)}</pre>
          </details>
        ))}
      </details>
    </JobSection>
  );
}
