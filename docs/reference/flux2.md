# FLUX.2 [dev] image LoRA (experimental)

Use captioned still images for text-to-image training. Klein, reference-image editing and automatic ComfyUI conversion are outside this recipe.

## Setup

Install the supported Musubi version in Settings. Accept the [model access terms and licence](https://huggingface.co/black-forest-labs/FLUX.2-dev) and authenticate the Hugging Face CLI with `hf auth login` if needed. Allow about 113 GB for weights, plus space for caches and checkpoints.

From the repository root in PowerShell 7, download only the required files. Skip the weight command if the files are already present. The processor command downloads five small files to the normal Hugging Face cache.

```powershell
$shards = 1..10 | ForEach-Object { 'text_encoder/model-{0:D5}-of-00010.safetensors' -f $_ }
hf download black-forest-labs/FLUX.2-dev flux2-dev.safetensors ae.safetensors @shards --local-dir models/flux2-dev
hf download mistralai/Mistral-Small-3.1-24B-Instruct-2503 chat_template.jinja config.json preprocessor_config.json tokenizer.json tokenizer_config.json --revision 6422280d08bb8453a133c022ef110d6fdef41559
```

Add the model folder to the allowed model roots in Settings. Select these files under FLUX.2 dev.

| Component   | Relative to models/flux2-dev                    |
| ----------- | ----------------------------------------------- |
| Transformer | `flux2-dev.safetensors`                         |
| Autoencoder | `ae.safetensors`                                |
| Mistral 3   | `text_encoder/model-00001-of-00010.safetensors` |

Keep all ten shards together. Use the original weights. Diffusers transformer/autoencoder folders and prequantized substitutes are unsupported. Review checks each shard. Each Run copies the verified processor into its isolated cache and works offline. Keep the processor in the Hub cache for new Runs.

## Training and sampling

Create a FLUX.2 dev job, add an image dataset with matching text captions, enter a sample prompt and review the configuration. Prepare caches before starting training. The default recipe uses 1024 px buckets, batch one, rank and alpha 8, learning rate 0.0001, AdamW8bit, BF16 computation, scaled FP8 transformer weights, gradient checkpointing, flux2_shift and 29 swapped blocks. Smaller source images may stay smaller with bucket upscaling disabled.

Mistral runs on the CPU for captions and sample prompts. Allow time for it to load again when sampling. Sample guidance defaults to 4 and applies to both periodic previews and the final image. The trainer reuses prompt embeddings during training. Final generation loads the saved LoRA with an explicit multiplier of 1. The GUI preserves the pinned trainer's tokenizer behaviour for compatibility. Transformers warns about the Mistral regex. Text containing combining marks, including some Indic scripts, can tokenize differently in tools that apply the newer regex.

## Measurements

Four-step feasibility runs on Windows 11, RTX 3090 (24 GiB), 96 GB host RAM, one square synthetic image, no previews. GPU figures are sampled device totals. Timings exclude preparation and startup.

| Resolution | Peak VRAM | Trainer seconds per step |
| ---------- | --------: | -----------------------: |
| 512        |  11.7 GiB |                      9.8 |
| 768        |  13.1 GiB |                     14.8 |
| 1024       |  14.7 GiB |                     26.2 |

At 1024 px, swapping 22 blocks used 18.4 GiB and took 27.3 seconds per step. CPU caption caching used about 46 GiB of Python working memory and took about 21 seconds per caption after loading. Each text cache is about 15.7 MB. A rank-8 FP32 LoRA was about 195 MB. Other ranks, longer runs, optimizer states and concurrent applications can change resource use substantially. These measurements establish execution only. They do not measure learning quality.

## GUI verification

On 9 December 2026 the Windows worker trained on two generated 512 px images using the pinned Musubi revision `37382f2`. It saved optimizer state and PNG previews at steps 2 and 4, then rendered a final image from the saved LoRA. A new segment loaded the step-4 state, changed sample guidance to 3.5 and produced a step-6 preview and checkpoint. A separate job reused both verified caches. The Edge workflow test uses synthetic execution.

The preview adapter temporarily allows up to eight CPU threads for Mistral, then restores the trainer's thread count. The short checks did not qualify long runs, higher ranks or image-edit training.

## Manual check

With setup complete, from the repository root run this command. Choose a fresh workspace name on subsequent runs.

```powershell
.\acceptance.cmd --workspace .cache/flux2-check --mode gpu --settings .state/settings.json --flux2
```

Open **FLUX2 acceptance 1**. Set a preview every two steps, save, review, prepare and start. Expect two image caches, four training steps, playable PNG previews, a saved LoRA and a final PNG. Check saved state in the Run. Repeat preparation without changing the images or captions to check cache reuse. This isolated workspace uses generated images and separate output folders. For a CPU-only interface check omit `--mode gpu --settings .state/settings.json`. Synthetic outputs cannot establish GPU support.
