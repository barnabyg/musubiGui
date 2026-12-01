import { useState } from 'react';
import { apiClient } from './api';
import type { RunOutputs } from './Outputs';
import { sizeLabel } from './runStatus';

type Converted = { name: string; bytes: number; file_url: string };

const request = apiClient(
  'The LoRA could not be converted. Refresh outputs and retry.',
);

// Qwen-Image 2.1 LoRAs need Diffusers keys before ComfyUI loads every module.
export function ComfyUIExport({ outputs }: { outputs: RunOutputs }) {
  const [converted, setConverted] = useState<Record<string, Converted>>({});
  const [working, setWorking] = useState<string>();
  const [error, setError] = useState<string>();
  const loras = (outputs.result?.outputs ?? []).filter(
    (item) =>
      item.kind === 'checkpoint' &&
      item.status === 'available' &&
      item.name.toLowerCase().endsWith('.safetensors'),
  );
  if (outputs.result?.job.family !== 'qwen21' || !loras.length) return null;
  async function convert(id: string, runId: string) {
    setWorking(id);
    setError(undefined);
    try {
      const result = await request<Converted>(
        `/api/runs/${runId}/outputs/${id}/comfyui`,
        'POST',
        {},
      );
      setConverted((current) => ({ ...current, [id]: result }));
    } catch (failure) {
      setError((failure as Error).message);
    } finally {
      setWorking(undefined);
    }
  }
  return (
    <section className="panel" aria-label="ComfyUI LoRAs">
      <h2>ComfyUI LoRAs</h2>
      <p>
        ComfyUI skips some Qwen-Image 2.1 modules of a LoRA saved by Musubi.
        Convert a LoRA to get a copy that loads completely. The original stays
        unchanged for Musubi and resume; copies are kept in the Run's{' '}
        <code>comfyui</code> folder.
      </p>
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      <ul>
        {loras.map((item) => {
          const copy = converted[item.id];
          return (
            <li key={item.id}>
              {item.name}{' '}
              <button
                disabled={working !== undefined}
                aria-label={`Convert ${item.name} for ComfyUI`}
                onClick={() => void convert(item.id, item.run_id)}
              >
                {working === item.id ? 'Converting…' : 'Convert for ComfyUI'}
              </button>
              {copy && (
                <>
                  {' '}
                  <a href={copy.file_url} download>
                    Download ComfyUI LoRA ({sizeLabel(copy.bytes)})
                  </a>
                </>
              )}
            </li>
          );
        })}
      </ul>
    </section>
  );
}
