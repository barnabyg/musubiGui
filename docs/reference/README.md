# GPU reference workflows

These are CLI acceptance scenarios, separate from the GUI's job execution. They call the
**managed** `musubi-tuner/` checkout and environment. These CLI commands do not update
training code; install or update it through Settings first. Ordinary verification does not run a GPU.

1. Run `launch.cmd`, install the supported version, save model/output/cache paths in Settings, and run diagnostics.
2. Stop the GUI if desired. Its backend is not required by these commands.
3. Run one scenario at a time from the repository root:

```powershell
.venv\Scripts\python.exe -m musubi_gui.reference wan
.venv\Scripts\python.exe -m musubi_gui.reference h3
.venv\Scripts\python.exe -m musubi_gui.reference qwen21
.venv\Scripts\python.exe -m musubi_gui.reference flux2
```

Each command prepares an original synthetic square fixture, writes dataset TOML,
executes latent caching → text caching → two LoRA training steps → sample generation,
then decodes the sample. H3 adds a same-stem PCM sine-tone sidecar and requires 100%
real-audio supervision in the latent-cache summary and decodable generated audio.
The synthetic fixture media/captions contain no downloaded/private media and measure
execution rather than model quality. Qwen-Image 2.1 uses two synthetic 512×512 images
instead of the clip, writes a PNG sample, and lays out the processor from the model download's
`processor` folder so its stages run with Hugging Face access off; see [its guide](qwen21.md).

FLUX.2 dev also uses two still images. Its [setup guide](flux2.md) covers the ten Mistral shards and the separate processor files needed for offline execution.

Prerequisites: the [target hardware](../../README.md#target-hardware), Git, the managed
Python environment with the supported upstream's dependencies, and the components listed in the
family guides.
Recipes pin upstream revision `37382f2018e62b67b719e740307af940fffaa0c9`.
The runner rejects other revisions. Settings updates the managed checkout to this pin.
This pin is a tested integration candidate, not a promise of upstream release stability.
It is on upstream's `dev` branch, for Qwen-Image 2.1; Wan and H3 were re-qualified on it,
including stop and resume ([evidence](evidence/pin-37382f2-requalification.json)).

Use `--settings C:\absolute\settings.json` for separate model and storage settings (checkout/Python fields are ignored), in the shape of
[this example from the target PC](settings.example.json), `--plan-only` to
validate and save commands without training, and `--stage-timeout 1800` to bound each stage.
Plan-only output always leaves support unresolved. Missing prerequisites exit 2 and retain
evidence where valid output/cache roots are configured; invalid setup paths fail before writes.
Ctrl+C stops the stage process tree and records an interrupted run.

Every attempt has unique output/cache directories. No stale checkpoint/sample can satisfy
a later attempt. `evidence.json` records exact commands, environment, revision, component
sizes/header identities, stage exits, timings, sampled process-tree RSS, host RAM use,
whole-device VRAM and free-disk deltas. Logs redact known environment secret values,
HF tokens, bearer tokens, URL credentials and URL queries. Models/caches/checkpoints/logs
and local settings remain ignored. No credentials should be entered into component paths.

Measurement limits: sampling can miss brief peaks and process-tree RSS can double-count
shared pages. Whole-device VRAM includes unrelated GPU applications. Disk deltas include
unrelated filesystem activity and are **not** a complete capacity estimate. The runner stops
a stage if observed process-tree RSS exceeds 60 GiB, but this polling guard is not a hard
memory cap. The measured host has 102,665,969,664 bytes (~95.6 GiB) usable RAM. Older
evidence records a 64 GB target, which no longer applies. Current successful scenarios
pass the execution support gate on this machine. Human playback/quality review remains
recommended. Successful smoke tests do not demonstrate useful learning or
production-resolution performance.

Follow [Wan](wan.md), [H3](h3.md), [Qwen-Image 2.1](qwen21.md) and [FLUX.2 dev](flux2.md) for recipes, actual evidence, limitations and manual checks.
The runner is intentionally limited to these recipes: no I2V/Ref2VA, full fine-tuning,
caption automation, remote hosting, job queue or resume support is introduced.

## Reference documents

- [Wan](wan.md): Wan 2.2 recipe, alternating high/low workflow, target-PC trials, network access and measured disk use.
- [H3](h3.md): MiniMax H3 recipe, target-PC trials including images and Triton on Windows, and measured disk use.
- [FLUX.2 dev](flux2.md) covers model setup, CPU text encoding, measurements and a GPU smoke check.
- [Qwen-Image 2.1](qwen21.md): components, the text-to-image recipe, target-PC capacity, measured disk use and ComfyUI conversion.
- [Offline Wan weight conversion](wan-conversion.md): converting existing scaled-FP8 Wan files to the native FP16 inputs the recipe needs.
- [Musubi Tuner caching](caching.md): how the pinned upstream builds and reuses latent and text caches, with a manual test.
- [Preview GPU memory selection](preview-memory.md): measured preview and final-sample memory profiles and a manual comparison command.
- [H3 LoRA training timing research](h3-training-timings-research.md): public evidence on typical H3 step times for the measured recipe.

The [README](../../README.md#licences-and-credits) gives the licences and credits.
