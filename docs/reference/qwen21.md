# Qwen-Image 2.1 reference

Qwen-Image 2.1 text-to-image LoRA training on the [target hardware](../../README.md#target-hardware),
with the pinned upstream `dev` revision `37382f2`. Upstream marks the architecture
experimental. Editing with control images, full fine-tuning and masked editing are not
supported by this application yet.

## Components

Download [Qwen/Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1), about 33 GB, into
a configured model root, and choose its folders in Settings:

| Setting                              | Folder         | Size                   |
| ------------------------------------ | -------------- | ---------------------- |
| Qwen-Image 2.1 DiT                   | `transformer`  | 14.2 GB BF16, 2 shards |
| Qwen-Image 2.1 VAE                   | `vae`          | 1.35 GB                |
| Qwen-Image 2.1 Qwen3-VL text encoder | `text_encoder` | 17.5 GB BF16, 4 shards |

From the repository root in PowerShell 7, with the
[Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli):

```powershell
hf download Qwen/Qwen-Image-2.1 --local-dir models\qwen21
```

Keep the download's `processor` folder beside `text_encoder`: Runs then use it with Hugging
Face access off, so no Run needs the network. Without it, the first Run downloads the
processor and later Runs reuse a verified copy under the cache root. Diagnostics report
which applies. A single BF16 safetensors file also works for the DiT and VAE. GGUF, NVFP4
and FP8 files without quantization metadata are rejected.

## Recipe

Latent caching uses the VAE; text caching runs the text encoder with `--fp8_vl`. Training
runs `qwen_image_21_train_network.py` with `networks.lora_qwen_image_21`, SDPA attention,
gradient checkpointing, BF16 mixed precision, `shift` timesteps with flow shift 3.0 by
default (upstream's LoRA example; the reference scenario keeps `qwen_shift`) and runtime
FP8 scaling (`--fp8_base --fp8_scaled`) of the BF16 DiT. Samples are PNG images from
`qwen_image_21_generate_image.py`. Upstream accepts at most 31 of the 32 blocks for swapping.

## Measurements

The reference scenario (`.venv\Scripts\python.exe -m musubi_gui.reference qwen21`) caches
two synthetic 512×512 images, trains two rank-4 steps with 16 blocks swapped and generates a
4-step 512×512 sample. It passed with Hugging Face access off for every stage
([evidence](evidence/qwen21-success.json)):

| Stage        | Time   | Peak device VRAM | Peak process RAM |
| ------------ | ------ | ---------------- | ---------------- |
| Latent cache | 11.9 s | 2.4 GiB          | 1.8 GiB          |
| Text cache   | 29.6 s | 11.2 GiB         | 16.8 GiB         |
| Training     | 22.4 s | 6.4 GiB          | 8.1 GiB          |
| Sample       | 36.2 s | 11.0 GiB         | 17.0 GiB         |

The new-job default was then measured through a Job and Run: 1024×1024, rank 16, no block
swapping, previews every 3 steps and an 8-step final sample. Training, previews and the
sample peaked at 19.2 GiB of the RTX 3090's 24 GiB, including about 1 GiB of desktop use.
Training took about 6.7 s per step, and about 11 s per step averaged over steps with a
preview. Save and stop at step 2 and a resume to step 6 completed
([evidence](evidence/qwen21-capacity.json)). For larger sizes or ranks, swap blocks: each
swapped block frees GPU memory but slows the step.

New jobs bucket with no upscaling, so portrait and landscape images train whole instead of
being centre-cropped to the square. Upstream buckets Qwen-Image 2.1 in 32-pixel steps without
exceeding the training area, so a 2:3 image trains at 832×1248, slightly fewer pixels than
1024×1024. A bucketed Run of 2:3 and 3:2 images, including 1024×1536 and 1536×1024 sources
scaled down into those buckets, peaked at 18,330 MiB with the same previews and final sample,
against 19,171 MiB for the square measurement, at about 11.7 s per step averaged with previews
([evidence](evidence/qwen21-bucketed.json)). The disk estimate uses the configured size, an
upper bound for bucketed latents, and previews use the sample size, not the buckets.

A rank-r LoRA takes about 85.9 KB + 10.49 MB × r: 168 MB at rank 16. Each image caches
a 64-channel BF16 latent (512 KB at 1024×1024) and a text embedding of about 140 KB for a
one-sentence caption.

## ComfyUI

ComfyUI fuses two MLP layers and skips their modules in a LoRA saved with Musubi's keys.
The app converts each LoRA for ComfyUI when training ends; download the copies from the Run's
Overview. See [Run outputs](../outputs.md). Upstream's
`convert_lora.py` turned the 672 keys of the measured rank-16 LoRA into 448 Diffusers keys,
including `img_mlp.gate_layer`.

Pinned sources: [Qwen-Image 2.1 guide](https://github.com/kohya-ss/musubi-tuner/blob/37382f2018e62b67b719e740307af940fffaa0c9/docs/qwen_image_21.md)
and [trainer](https://github.com/kohya-ss/musubi-tuner/blob/37382f2018e62b67b719e740307af940fffaa0c9/src/musubi_tuner/qwen_image_21_train_network.py).
