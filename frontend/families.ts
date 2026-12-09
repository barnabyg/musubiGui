// The model families a Job can train; mirrors musubi_gui/families.py, which stays the authority.
export type Family = 'wan' | 'h3' | 'qwen21' | 'flux2';

export const families: Family[] = ['wan', 'h3', 'qwen21', 'flux2'];

// Short names for buttons and generated job names, and the model each one trains.
export const familyNames: Record<Family, string> = {
  wan: 'Wan',
  h3: 'H3',
  qwen21: 'Qwen-Image 2.1',
  flux2: 'FLUX.2 [dev]',
};
export const familyModels: Record<Family, string> = {
  wan: 'Wan T2V',
  h3: 'H3 T2VA',
  qwen21: 'Qwen-Image 2.1 T2I',
  flux2: 'FLUX.2 [dev] T2I',
};

export const familyComponents: Record<Family, string[]> = {
  wan: ['wan_low', 'wan_high', 'wan_vae', 'wan_t5'],
  h3: ['h3_dit', 'h3_video_vae', 'h3_audio_vae', 'h3_text'],
  flux2: ['flux2_dit', 'flux2_vae', 'flux2_text'],
  qwen21: ['qwen21_dit', 'qwen21_vae', 'qwen21_text'],
};

// Components upstream reads from a Diffusers or Transformers folder.
export const folderComponents = new Set(familyComponents.qwen21);

export const geometryStep: Record<Family, number> = {
  wan: 16,
  h3: 32,
  qwen21: 32,
  flux2: 16,
};
export const maxBlocksToSwap: Record<Family, number> = {
  wan: 38,
  h3: 48,
  qwen21: 31,
  flux2: 29,
};

// Families that train and sample still images only.
export const imageOnlyFamily = (family: Family) =>
  family === 'qwen21' || family === 'flux2';
