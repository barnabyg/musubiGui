import { useEffect, useRef, useState } from 'react';
import { apiClient } from './api';
import type { ComfyUICopy, RunOutputs } from './Outputs';
import { sizeLabel } from './runStatus';

const request = apiClient(
  'The LoRA could not be converted. Refresh outputs and retry.',
);

// Qwen-Image 2.1 LoRAs need Diffusers keys before ComfyUI loads every module. The backend
// converts them when training ends; Convert covers a LoRA that has no current copy.
export function ComfyUIExport({ outputs }: { outputs: RunOutputs }) {
  const [converted, setConverted] = useState<Record<string, ComfyUICopy>>({});
  const [working, setWorking] = useState<string>();
  const [error, setError] = useState<string>();
  const result = outputs.result;
  const converting = result?.comfyui_state === 'converting';
  const reload = useRef(outputs.reload);
  useEffect(() => {
    reload.current = outputs.reload;
  });
  // Picks up each copy as the background conversion writes it.
  useEffect(() => {
    if (!converting) return;
    const timer = setInterval(() => reload.current(), 5000);
    return () => clearInterval(timer);
  }, [converting]);
  const loras = (result?.outputs ?? []).filter(
    (item) =>
      item.kind === 'checkpoint' &&
      item.status === 'available' &&
      item.name.toLowerCase().endsWith('.safetensors'),
  );
  if (result?.job.family !== 'qwen21' || !loras.length) return null;
  async function convert(id: string, runId: string) {
    setWorking(id);
    setError(undefined);
    try {
      const copy = await request<ComfyUICopy>(
        `/api/runs/${runId}/outputs/${id}/comfyui`,
        'POST',
        {},
      );
      setConverted((current) => ({ ...current, [id]: copy }));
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
        ComfyUI skips some Qwen-Image 2.1 modules of a LoRA saved by Musubi, so
        each LoRA is converted to a copy that loads completely when training
        ends. The original stays unchanged for Musubi and resume; copies are
        kept in the Run's <code>comfyui</code> folder.
      </p>
      {result.comfyui_state === 'failed' && result.comfyui_error && (
        <p className="error">
          Automatic conversion failed: {result.comfyui_error}
        </p>
      )}
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      <ul>
        {loras.map((item) => {
          const copy = item.comfyui ?? converted[item.id];
          return (
            <li key={item.id}>
              {item.name}{' '}
              {copy ? (
                <a href={copy.file_url} download>
                  Download ComfyUI LoRA ({sizeLabel(copy.bytes)})
                </a>
              ) : converting ? (
                <span role="status">Converting for ComfyUI…</span>
              ) : (
                <button
                  disabled={working !== undefined}
                  aria-label={`Convert ${item.name} for ComfyUI`}
                  onClick={() => void convert(item.id, item.run_id)}
                >
                  {working === item.id ? 'Converting…' : 'Convert for ComfyUI'}
                </button>
              )}
            </li>
          );
        })}
      </ul>
    </section>
  );
}
