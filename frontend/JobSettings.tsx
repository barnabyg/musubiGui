import { HelpLink } from './Help';
import { JobSection } from './JobSection';
import type { RefObject } from 'react';
import { JobDatasets } from './JobDatasets';
import { JobDatasetResolutions } from './JobDatasetResolutions';
import { componentLabels } from './labels';
import {
  familyComponents,
  familyNames,
  folderComponents,
  geometryStep,
  imageOnlyFamily,
  maxBlocksToSwap,
} from './families';
import type { JobFields } from './jobFields';
import { fieldId } from './jobRules';
import type {
  DatasetOption,
  Job,
  JobConfig,
  SetConfig,
  TrainingOptions,
} from './jobTypes';
import { PathField } from './PathField';
import type { JobMedia } from './jobMedia';

const extractionModes: {
  value: JobConfig['frame_extraction'];
  label: string;
  help: string;
}[] = [
  {
    value: 'head',
    label: 'Head: first window only',
    help: 'One window per clip, from its start. The rest of each clip is not trained.',
  },
  {
    value: 'chunk',
    label: 'Chunk: consecutive windows',
    help: 'Non-overlapping windows: a clip yields floor(length ÷ frames) windows; a shorter remainder is dropped.',
  },
  {
    value: 'slide',
    label: 'Slide: a window every stride',
    help: 'A clip yields floor((length − frames) ÷ stride) + 1 windows; a stride below the frame count overlaps them.',
  },
  {
    value: 'uniform',
    label: 'Uniform: evenly spaced windows',
    help: 'Up to the sample count of windows per long-enough clip, spread evenly from its start to its end. Positions that coincide on a short clip are cached once.',
  },
];

export function JobIdentity({
  job,
  busy,
  fields,
  edit,
  config,
  nameField,
  datasets,
  models,
  modelRoots,
}: {
  job: Job;
  busy: boolean;
  fields: JobFields;
  edit: (next: Job) => void;
  config: SetConfig;
  nameField: RefObject<HTMLInputElement | null>;
  datasets: DatasetOption[];
  models: Record<string, string>;
  modelRoots: string[];
}) {
  const { problemProps, problemText } = fields;
  return (
    <JobSection className="panel" id="job-section-job">
      <h2>Job & dataset</h2>
      <label className="field">
        Job name
        <input
          id={fieldId('name')}
          ref={nameField}
          disabled={busy}
          value={job.name}
          onChange={(event) => edit({ ...job, name: event.target.value })}
          {...problemProps('name')}
        />
        {problemText('name')}
      </label>
      <JobDatasets
        job={job}
        busy={busy}
        fields={fields}
        edit={edit}
        datasets={datasets}
      />
      <label className="field">
        Recipe
        <select
          id={fieldId('recipe')}
          {...problemProps('recipe')}
          disabled={busy}
          value={job.config.recipe}
          onChange={(event) =>
            edit({
              ...job,
              config: {
                ...job.config,
                recipe: event.target.value,
                save_state:
                  event.target.value === 'alternating'
                    ? true
                    : job.config.save_state,
              },
            })
          }
        >
          {job.family === 'wan' ? (
            <>
              {job.config.recipe === 'low-noise' && (
                <option value="low-noise" disabled>
                  Choose alternating high/low training
                </option>
              )}
              <option value="alternating">
                Wan alternating low/high experts · T2V A14B
              </option>
            </>
          ) : imageOnlyFamily(job.family) ? (
            <option value="text-to-image">
              {familyNames[job.family]} text-to-image LoRA
            </option>
          ) : (
            <option value="guidance-loss">H3 guidance loss · T2VA</option>
          )}
        </select>
        {problemText('recipe')}
        {fields.resumeHint('recipe')}
        <small>
          {job.family === 'wan' ? (
            job.config.recipe === 'alternating' ? (
              <>
                Both experts train in alternating phases and both trained LoRAs
                are used for the final sample. Each switch restores that
                expert’s optimizer, scheduler and RNG; Musubi starts a fresh
                dataset pass.
              </>
            ) : (
              <>
                Select alternating low/high experts to train both models.
                Optimizer state saving will be enabled.
              </>
            )
          ) : job.family === 'flux2' ? (
            <>
              Experimental LoRA training for captioned images. Choose the
              original FLUX.2 [dev] weights and the first Mistral shard. Keep
              all ten shards together. Reference images and Klein models are
              unsupported.
            </>
          ) : job.family === 'qwen21' ? (
            <>
              Trains a LoRA on captioned images with the dedicated Qwen-Image
              2.1 scripts. Upstream marks this architecture experimental.
              Editing with control images is not supported yet.
            </>
          ) : (
            <>
              Released FL2VA base used for the T2VA task, joint video/audio
              losses, unconditional text caching, guidance scale 4 and sigma
              minimum 0.15.
            </>
          )}
        </small>
      </label>
      {job.family === 'wan' &&
        job.config.recipe === 'alternating' &&
        fields.number(
          'Steps per expert before switching',
          'expert_interval',
          'Optimizer updates, after gradient accumulation. Starts with low-noise. Loading each expert again adds overhead. A fresh dataset pass can repeat examples before others are seen.',
        )}
      <details>
        <summary>Model components</summary>
        <p>
          <HelpLink topic="Model paths" />
        </p>
        {familyComponents[job.family].map((key) => (
          <PathField
            key={key}
            label={componentLabels[key]}
            inputId={fieldId(key)}
            help={
              job.config.components[key]
                ? 'Job override'
                : models[key]
                  ? 'Inherited from Settings'
                  : folderComponents.has(key)
                    ? 'Choose the model folder here or set the default in Settings.'
                    : 'Choose a file here or set the default in Settings.'
            }
            kind={folderComponents.has(key) ? 'folder' : 'file'}
            roots={modelRoots}
            disabled={busy}
            inheritedValue={models[key]}
            value={job.config.components[key] ?? ''}
            onChange={(value) =>
              config('components', {
                ...job.config.components,
                [key]: value.trim() ? value : '',
              })
            }
          />
        ))}
      </details>
    </JobSection>
  );
}

export function JobControls({
  job,
  busy,
  fields,
  config,
  edit,
  datasets,
  media,
}: {
  job: Job;
  busy: boolean;
  fields: JobFields;
  config: SetConfig;
  edit: (next: Job) => void;
  datasets: DatasetOption[];
  media: JobMedia;
}) {
  const { problemProps, problemText, number, toggle } = fields;
  return (
    <>
      <JobSection className="panel" id="job-section-dataset">
        <h2>Dataset preparation</h2>
        <h3>Default training resolution</h3>
        <p className="hint">
          Used by datasets without a custom resolution. Changing this default
          leaves custom dataset resolutions unchanged. Set sample and preview
          resolution in Samples.
        </p>
        <div className="number-row">
          {number('Default training width', 'width')}
          {number('Default training height', 'height')}
        </div>
        <JobDatasetResolutions
          job={job}
          busy={busy}
          fields={fields}
          edit={edit}
          datasets={datasets}
        />
        <div className="number-row">
          {!media.imageOnly &&
            number(
              'Frames',
              'frames',
              'Frames per training video window. Images each use one frame; sample duration is configured in Samples.',
            )}
          {number(
            'Repeats',
            'repeats',
            'The default for datasets that leave theirs blank.',
          )}
          {number('Dataset batch size', 'batch_size')}
        </div>
        <p className="hint">
          {`${familyNames[job.family]} width and height require multiples of ${geometryStep[job.family]}.`}{' '}
          {!imageOnlyFamily(job.family) &&
            (!media.imageOnly ||
              job.config.sample_enabled ||
              job.config.preview_every > 0) &&
            (job.family === 'wan'
              ? 'Videos and samples require 4*n+1 frames; 33 frames is measured on the target PC. '
              : 'Videos and samples require 17*n+5 frames between 124 and 345; 124 frames is measured on the target PC. ')}
          Keep the batch size at one for the target-PC recipe.
        </p>
        {!media.imageOnly && (
          <>
            <div className="columns">
              <label className="field">
                Frame extraction
                <select
                  id={fieldId('frame_extraction')}
                  {...problemProps('frame_extraction')}
                  value={job.config.frame_extraction}
                  disabled={busy}
                  onChange={(event) =>
                    config(
                      'frame_extraction',
                      event.target.value as JobConfig['frame_extraction'],
                    )
                  }
                >
                  {extractionModes.map((mode) => (
                    <option
                      key={mode.value}
                      value={mode.value}
                      disabled={job.family === 'h3' && mode.value !== 'head'}
                    >
                      {mode.label}
                    </option>
                  ))}
                </select>
                {problemText('frame_extraction')}
                {fields.resumeHint('frame_extraction')}
              </label>
              {job.config.frame_extraction === 'slide' &&
                number('Slide stride', 'frame_stride')}
              {job.config.frame_extraction === 'uniform' &&
                number('Windows per clip', 'frame_sample')}
            </div>
            <p className="hint">
              {
                extractionModes.find(
                  (mode) => mode.value === job.config.frame_extraction,
                )?.help
              }{' '}
              {job.family === 'wan'
                ? 'Clip length is counted after resampling to 16 fps. Review lists each clip’s cached windows; more windows mean a larger cache and longer epochs.'
                : 'H3 uses head only: audio alignment is inspected for each clip’s first window, so other modes are not qualified.'}
            </p>
          </>
        )}
        {toggle('Enable bucketing', 'enable_bucket')}
        {toggle('Do not upscale buckets', 'bucket_no_upscale')}
        <h3>Caching</h3>
        <p className="hint">
          <HelpLink topic="Cache reuse" />
        </p>
        <div className="columns">
          {(
            [
              ['Latent caching', 'latent_cache_policy'],
              ['Text embedding caching', 'text_cache_policy'],
            ] as const
          ).map(([label, key]) => (
            <label className="field" key={key}>
              {label}
              <select
                value={job.config[key]}
                disabled={busy}
                onChange={(event) =>
                  config(key, event.target.value as 'reuse' | 'rebuild')
                }
              >
                <option value="reuse">Reuse compatible cache</option>
                <option value="rebuild">Rebuild cache</option>
              </select>
              {fields.resumeHint(key)}
            </label>
          ))}
        </div>
        {job.family === 'h3' && !media.imageOnly && (
          <label className="field">
            Audio policy
            <select
              value={job.config.audio_policy}
              disabled={busy}
              onChange={(event) =>
                config(
                  'audio_policy',
                  event.target.value as JobConfig['audio_policy'],
                )
              }
            >
              <option value="require">
                Require valid supervised audio for every included video
              </option>
              <option value="allow-missing">
                Allow absent audio; exclude missing audio from supervision
              </option>
            </select>
            <small>
              Malformed supplied audio always blocks preparation. Sources
              resolve explicit → same-stem sidecar → embedded track. Original
              media is never repaired.
            </small>
            {fields.resumeHint('audio_policy')}
          </label>
        )}
      </JobSection>
      <JobSection className="panel" id="job-section-advanced">
        <h2>Memory</h2>
        {number(
          'Blocks to swap',
          'blocks_to_swap',
          job.family === 'wan'
            ? '0–38 of 40 blocks; 36 is the reference default.'
            : job.family === 'flux2'
              ? `0–${maxBlocksToSwap.flux2}. Keep 29 on a 24 GB GPU. Swapping fewer blocks uses more VRAM and did not improve speed in the 1024 px trial.`
              : job.family === 'qwen21'
                ? `0–${maxBlocksToSwap.qwen21} of 32 blocks; upstream rejects 32. Fewer swapped blocks train faster but use more GPU memory.`
                : '0–48 of 50 blocks; 48 is the reference default and upstream rejects 49. H2D-only swapping is required.',
        )}
        {toggle('Gradient checkpointing', 'gradient_checkpointing')}
        {job.family === 'flux2' ? (
          job.config.fp8_scaled ? (
            <p className="hint">
              The trainer converts the transformer to scaled FP8 at load time.
            </p>
          ) : (
            toggle(
              'Runtime FP8 scaling',
              'fp8_scaled',
              'Required for FLUX.2 [dev].',
            )
          )
        ) : job.family === 'qwen21' ? (
          <>
            {toggle(
              'Runtime FP8 scaling',
              'fp8_scaled',
              'Loads the BF16 DiT as scaled FP8, roughly halving its GPU memory. Turn off to train in BF16.',
            )}
            {job.config.block_swap_h2d_only &&
              toggle('H2D-only block swapping', 'block_swap_h2d_only')}
            {job.config.offload_inactive_dit &&
              toggle('Offload inactive DiT', 'offload_inactive_dit')}
          </>
        ) : job.family === 'wan' ? (
          <>
            {toggle(
              'Runtime FP8 scaling',
              'fp8_scaled',
              'Converts native FP16 sources at load time. Saved scaled-FP8 artifacts are incompatible.',
            )}
            {toggle(
              'Offload inactive DiT',
              'offload_inactive_dit',
              'Not supported by this recipe; experts load one at a time. Review will explain conflicts.',
            )}
            {job.config.block_swap_h2d_only &&
              toggle('H2D-only block swapping', 'block_swap_h2d_only')}
          </>
        ) : (
          <>
            {toggle(
              'H2D-only block swapping',
              'block_swap_h2d_only',
              'Required for the guidance-loss restart forward; classic swapping failed in the reference scenario.',
            )}
            {job.config.fp8_scaled &&
              toggle('Runtime FP8 scaling', 'fp8_scaled')}
            {job.config.offload_inactive_dit &&
              toggle('Offload inactive DiT', 'offload_inactive_dit')}
          </>
        )}
        <h2>Checkpoints</h2>
        <label className="field">
          LoRA save precision
          <select
            id={fieldId('save_precision')}
            aria-label="LoRA save precision"
            value={job.config.save_precision}
            disabled={busy}
            onChange={(event) =>
              config(
                'save_precision',
                event.target.value as JobConfig['save_precision'],
              )
            }
          >
            <option value="fp16">FP16 (default)</option>
            <option value="bf16">BF16</option>
            <option value="fp32">FP32</option>
          </select>
          <small>
            FP16 and BF16 use about half the space of FP32. Saved training state
            keeps its original precision.
          </small>
          {fields.resumeHint('save_precision')}
        </label>
        <div className="number-row">
          {number('Save every N steps', 'save_every')}
          {job.config.recipe === 'alternating' &&
            job.config.wan_steps_per_expert !== false && (
              <p className="hint">
                Both experts save at each interval in their own trained steps.
              </p>
            )}
          {number(
            'Maximum checkpoint saves to keep',
            'keep_checkpoints',
            '0 keeps all saves. Applies per expert; final results and states needed for restoration are protected and may exceed the limit. A training resumed in segments counts its saves across all segments by step, and its latest segment’s limit applies.',
          )}
        </div>
        {toggle(
          'Save optimizer/training state',
          'save_state',
          'A LoRA checkpoint alone is not resumable optimizer state.',
        )}
      </JobSection>
    </>
  );
}

function timestepHelp({ family, config }: Job) {
  const strategy = config.timestep_sampling;
  if (family === 'flux2')
    return 'FLUX.2 shift adapts timestep sampling to image size.';
  if (family === 'h3')
    return 'The pinned H3 trainer supports Uniform only, sharing one base draw between video and audio.';
  if (family === 'qwen21') {
    if (strategy === 'qwen_shift')
      return 'Shifts a sigmoid distribution by the image size, as Qwen-Image does: larger images favour noisier timesteps.';
    if (strategy === 'uniform')
      return 'Equal probability across all timesteps.';
    if (strategy === 'sigmoid')
      return 'Concentrates draws around the middle timesteps. Scale controls the spread.';
    return 'Shifts a sigmoid distribution toward noisier timesteps by a fixed flow shift.';
  }
  if (strategy === 'uniform')
    return 'Equal probability across the active expert’s timestep range.';
  if (strategy === 'sigmoid')
    return 'Concentrates draws around the middle of the active expert’s range. Scale controls the spread.';
  return 'Shifts a sigmoid distribution toward noisier timesteps. The default shift 3 and scale 1 preserve the original recipe.';
}

export function JobTrainingControls({
  job,
  busy,
  fields,
  config,
  trainingOptions,
}: {
  job: Job;
  busy: boolean;
  fields: JobFields;
  config: SetConfig;
  trainingOptions: TrainingOptions;
}) {
  const { problemProps, problemText, number } = fields;
  const fixedStrategy =
    job.family === 'flux2'
      ? 'flux2_shift'
      : job.family === 'h3'
        ? 'uniform'
        : null;
  return (
    <>
      <h3>LoRA & optimizer</h3>
      <label className="field">
        Optimizer
        <select
          id={fieldId('optimizer')}
          aria-label="Optimizer"
          value={job.config.optimizer}
          disabled={busy}
          {...problemProps('optimizer')}
          onChange={(event) =>
            config('optimizer', event.target.value as JobConfig['optimizer'])
          }
        >
          {trainingOptions.optimizers.map((optimizer) => (
            <option key={optimizer} value={optimizer}>
              {optimizer}
            </option>
          ))}
          {!trainingOptions.optimizers.includes(job.config.optimizer) && (
            <option value={job.config.optimizer} disabled>
              {job.config.optimizer} (unavailable)
            </option>
          )}
        </select>
        {problemText('optimizer')}
        <small>{trainingOptions.reason}</small>
        {fields.resumeHint('optimizer')}
      </label>
      <label className="field">
        Timestep strategy
        <select
          id={fieldId('timestep_sampling')}
          aria-label="Timestep strategy"
          value={job.config.timestep_sampling}
          disabled={busy || job.config.timestep_sampling === fixedStrategy}
          {...problemProps('timestep_sampling')}
          onChange={(event) =>
            config(
              'timestep_sampling',
              event.target.value as JobConfig['timestep_sampling'],
            )
          }
        >
          {job.family === 'qwen21' && (
            <option value="qwen_shift">Qwen shift</option>
          )}
          {!fixedStrategy && <option value="shift">Shift</option>}
          {!fixedStrategy && <option value="sigmoid">Sigmoid</option>}
          {job.family === 'flux2' ? (
            <option value="flux2_shift">FLUX.2 shift</option>
          ) : (
            <option value="uniform">Uniform</option>
          )}
          {fixedStrategy && job.config.timestep_sampling !== fixedStrategy && (
            <option value={job.config.timestep_sampling} disabled>
              Unsupported: {job.config.timestep_sampling}
            </option>
          )}
        </select>
        {problemText('timestep_sampling')}
        <small>{timestepHelp(job)}</small>
      </label>
      {!fixedStrategy && job.config.timestep_sampling !== 'uniform' && (
        <div className="number-row">
          {number(
            'Sigmoid scale',
            'sigmoid_scale',
            '0.001–1000. Larger values spread draws toward the range edges.',
          )}
          {job.config.timestep_sampling === 'shift' &&
            number(
              'Flow shift',
              'discrete_flow_shift',
              '0.001–1000. Values above one favour noisier timesteps.',
            )}
        </div>
      )}
      {job.family === 'wan' && (
        <p className="hint">
          {job.config.timestep_sampling === 'shift' &&
          job.config.discrete_flow_shift === 3 &&
          job.config.sigmoid_scale === 1
            ? 'Original recipe: preserve the distribution within each expert’s range.'
            : 'The selected distribution is scaled into each expert’s range, keeping every draw inside it.'}
        </p>
      )}
      <div className="number-row">
        {number('LoRA rank', 'rank')}
        {number('LoRA alpha', 'alpha')}
        {number('Learning rate', 'learning_rate')}
        {number('Gradient accumulation', 'gradient_accumulation')}
      </div>
    </>
  );
}
