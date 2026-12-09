// One source for model component names, so Settings and Jobs can't describe them differently.
export const componentLabels: Record<string, string> = {
  wan_low: 'Wan low-noise DiT',
  wan_high: 'Wan high-noise DiT',
  wan_vae: 'Wan 2.1 VAE',
  wan_t5: 'Wan T5 encoder',
  h3_dit: 'H3 DiT',
  h3_video_vae: 'H3 video VAE',
  h3_audio_vae: 'H3 audio VAE',
  h3_text: 'H3 Qwen text encoder',
  flux2_dit: 'FLUX.2 [dev] DiT (flux2-dev.safetensors)',
  flux2_vae: 'FLUX.2 [dev] autoencoder (ae.safetensors)',
  flux2_text: 'FLUX.2 [dev] Mistral 3 text encoder (first of 10 shards)',
  qwen21_dit: 'Qwen-Image 2.1 DiT',
  qwen21_vae: 'Qwen-Image 2.1 VAE',
  qwen21_text: 'Qwen-Image 2.1 Qwen3-VL text encoder',
};

export function plural(count: number, noun: string) {
  return `${count} ${noun}${count === 1 ? '' : 's'}`;
}

// What a dataset holds, worked out from its files: there is no stored image or video type.
export function contentsLabel(counts: { images: number; videos: number }) {
  const parts = [
    counts.images ? plural(counts.images, 'image') : '',
    counts.videos ? plural(counts.videos, 'video') : '',
  ].filter(Boolean);
  return parts.join(' · ') || 'No included media';
}
