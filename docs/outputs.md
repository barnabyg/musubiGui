# Run outputs

Open **Stage logs and diagnostics** in Run Overview. Select the output folder path and
paste it into File Explorer. Collect LoRAs directly from the Run folder. A checkpoint
and its saved-state folder use the frozen Job name and revision, for example
`My-Job-r2.safetensors` and `state/My-Job-r2-state/`. Alternating Wan filenames identify
each expert and its step or phase.

The Run creates subfolders as it needs them.

| Subfolder  | Contents                                                             |
| ---------- | -------------------------------------------------------------------- |
| `media/`   | Frozen training media, captions and any separate audio               |
| `samples/` | Generated media, including native previews under `samples/sample/`   |
| `state/`   | Optimizer and training states used to resume                         |
| `config/`  | Frozen inputs, dataset configuration, preview prompts and provenance |
| `logs/`    | Stage logs, timing and performance reports, and training bookkeeping |
| `comfyui/` | ComfyUI copies of Qwen-Image 2.1 LoRAs, made when training ends      |

Retries and resumed segments use the same layout.

## Qwen-Image 2.1 LoRAs in ComfyUI

ComfyUI fuses two Qwen-Image 2.1 MLP layers and skips their modules in a LoRA saved with
Musubi's keys. When a Qwen-Image 2.1 Run's training completes or stops, a background task
first applies checkpoint retention, then runs the pinned upstream `convert_lora.py` on each
remaining LoRA to write a copy with Diffusers keys to `comfyui/<name>-comfyui.safetensors`.
Run Overview lists the LoRAs under **ComfyUI LoRAs**, showing **Converting for ComfyUI…**
until each copy is ready to download. If conversion fails, the panel shows why and
**Convert for ComfyUI** retries a LoRA on request; a restart resumes conversions it
interrupted. The original LoRA is unchanged and stays the one Musubi uses for samples and
resume. A copy is reused unless the LoRA was written since. Checkpoint retention and
deduplication don't read the `comfyui` folder; deleting the Run removes it.

On **Samples**, select a generated image, video or audio file to view it, inspect its
metadata or download it. Files the browser cannot preview still offer a download.
**Refresh outputs** rescans the inventory and lets you retry playback. A training resumed
in segments lists samples from its segments in step order. The output path under
**Stage logs and diagnostics** belongs to the selected Run.

The inventory survives restart and keeps previously observed missing files. It refreshes
as the Run or its stages change, preserving the selected output and playback.
You can delete older step-numbered LoRAs in File Explorer after reviewing their previews.
They stay marked as missing in the inventory without raising an error when you stop the Run.
For alternating Wan, keep the latest checkpoint for each expert for sampling and resume.
Output warnings such as incomplete Wan pairs appear in Overview. Sample-specific
errors appear when you select the sample. H3 video samples without a decodable audio
stream appear as incomplete joint audio/video output.

Every file request resolves the path inside the originating Run directory and both its
recorded and current Settings output roots. Changing the configured root blocks access
to old locations until the original root is restored. [Delete run](runs-lifecycle.md#deleting-a-run)
removes the Run's outputs and index entry. Copy files you want to keep first.

## Output and comparison APIs

`GET /api/runs/{id}/outputs?chain=true` lists checkpoints and samples with their global
`step` and `segment` (`run_id`, `position`, `revision`, `status`). It returns
`segments` and `latest` for the training. Each file is served by the Run that made it.
Without `chain`, a segment lists its own files.

`GET /api/runs/{id}/compare/{other_id}` reports differences between the two saved Runs'
recorded settings, dataset manifests and provenance.

## Manual verification

From the repository root in PowerShell 7, launch the isolated CPU fixture.

```powershell
.\acceptance.cmd --workspace ".cache/paired-outputs-$([guid]::NewGuid())" --wan-paired
```

Review and start a seeded Wan Job. Open its completed Run and expand **Stage logs and
diagnostics**. Paste the output path into File Explorer and verify the low- and high-noise
checkpoint files are directly in the Run folder, with saved states under `state/` and
generated videos under `samples/`. Choose **Samples**, play the generated video and use **Refresh
outputs**. Expect the selected video to stay selected and keep playing. Repeat at a narrow
viewport.

Focused verification:

```powershell
.venv\Scripts\python.exe -m pytest tests/python/test_outputs_api.py -q
npm.cmd run test:browser -- tests/browser/outputs.spec.ts tests/browser/run-outputs.spec.ts
```
