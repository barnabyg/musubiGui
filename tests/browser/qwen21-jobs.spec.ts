import { expect, test } from '@playwright/test';
import { runWorkspace } from './runHarness';

test('a new Qwen-Image 2.1 job offers only image datasets and hides video-only settings', async ({
  page,
}) => {
  const app = await runWorkspace({ qwen21: true });
  try {
    const images = app.manifest.jobs.find((job) => job.family === 'qwen21')!;
    await page.setViewportSize({ width: 1366, height: 768 });
    await page.goto(`${app.url}/#/jobs`);
    await page
      .getByRole('button', { name: 'New Qwen-Image 2.1 job', exact: true })
      .click();
    await expect(page.getByLabel('Job name', { exact: true })).toHaveValue(
      'New Qwen-Image 2.1 job',
    );
    await expect(page.getByRole('combobox', { name: /^Recipe/ })).toHaveValue(
      'text-to-image',
    );

    // Video-only datasets aren't offered; the image dataset is.
    const add = page.getByRole('combobox', { name: 'Add a dataset' });
    const offered = await add.locator('option').allTextContents();
    expect(offered.some((text) => text.startsWith('QWEN21 images'))).toBe(true);
    expect(offered.some((text) => text.startsWith('WAN acceptance'))).toBe(
      false,
    );
    await expect(
      page.getByText('so only image datasets are offered'),
    ).toBeVisible();
    await add.selectOption(images.dataset_id);
    await page
      .getByRole('button', { name: 'Add dataset', exact: true })
      .click();
    await expect(
      page.getByRole('list', { name: 'Datasets in this job' }),
    ).toContainText('QWEN21 images');

    await page
      .getByRole('tab', { name: 'Dataset preparation', exact: true })
      .click();
    await expect(page.getByLabel('Frames', { exact: true })).toHaveCount(0);
    await expect(page.getByLabel('Frame extraction')).toHaveCount(0);
    await expect(
      page.getByText(
        'Qwen-Image 2.1 width and height require multiples of 32.',
      ),
    ).toBeVisible();
    // New Qwen-Image 2.1 drafts bucket, so portraits and landscapes aren't centre-cropped.
    await expect(
      page.getByLabel('Enable bucketing', { exact: true }),
    ).toBeChecked();
    await expect(
      page.getByLabel('Do not upscale buckets', { exact: true }),
    ).toBeChecked();
    await page
      .getByLabel('Default training width', { exact: true })
      .fill('1000');
    await expect(
      page.getByText('Enter at least 64, in multiples of 32.'),
    ).toBeVisible();
    await page
      .getByLabel('Default training width', { exact: true })
      .fill('768');

    await page.getByRole('tab', { name: 'Training', exact: true }).click();
    await expect(page.getByLabel('Timestep strategy')).toHaveValue('shift');
    await expect(page.getByLabel('Flow shift', { exact: true })).toHaveValue(
      '3',
    );
    await expect(
      page.getByLabel('Sigmoid scale', { exact: true }),
    ).toBeVisible();

    await page.getByRole('tab', { name: 'Samples', exact: true }).click();
    await page
      .getByRole('textbox', { name: 'Sample prompt' })
      .fill('A red square on a blue field.');
    await expect(page.getByLabel('Sample duration (seconds)')).toHaveCount(0);
    await expect(page.getByText(/1 frames · image sample/)).toBeVisible();

    await page
      .getByRole('button', { name: 'Review configuration', exact: true })
      .click();
    const review = page.getByRole('region', { name: 'Configuration review' });
    await expect(review).toContainText('Review passed', { timeout: 240_000 });

    await page.getByRole('button', { name: 'More job actions' }).click();
    await expect(page.getByRole('menuitem')).toContainText([
      'Change model to Wan T2V',
      'Change model to H3 T2VA',
    ]);
  } finally {
    await app.close();
  }
});

test('Settings takes Qwen-Image 2.1 model folders', async ({ page }) => {
  const app = await runWorkspace({ qwen21: true });
  try {
    await page.goto(`${app.url}/#/settings`);
    await page.getByText('Model component paths').click();
    for (const label of [
      'Qwen-Image 2.1 DiT',
      'Qwen-Image 2.1 VAE',
      'Qwen-Image 2.1 Qwen3-VL text encoder',
    ])
      await expect(page.getByLabel(label, { exact: true })).toBeVisible();
  } finally {
    await app.close();
  }
});

test('a Qwen-Image 2.1 Run converts its LoRA for ComfyUI when training ends', async ({
  page,
}) => {
  const app = await runWorkspace({ qwen21: true });
  try {
    const job = app.manifest.jobs.find((item) => item.family === 'qwen21')!;
    await app.post('/api/runs/prepare', { job_id: job.id, start: true });
    await page.goto(app.url);
    await page.getByRole('button', { name: 'Runs', exact: true }).click();
    await page
      .getByRole('button', { name: `${job.name} · QWEN21 · r1`, exact: true })
      .click();
    await expect(
      page.getByText('State: Completed', { exact: true }),
    ).toBeVisible({ timeout: 240_000 });
    const panel = page.getByRole('region', { name: 'ComfyUI LoRAs' });
    // Converted without a click, the interval LoRA too: the panel picks up each copy once written.
    await expect(
      panel.getByRole('link', { name: /Download ComfyUI LoRA/ }),
    ).toHaveCount(2, { timeout: 240_000 });
    const download = panel
      .getByRole('listitem')
      .filter({ hasText: `${job.name.replaceAll(' ', '-')}-r1.safetensors` })
      .getByRole('link', { name: /Download ComfyUI LoRA/ });
    await expect(download).toBeVisible({ timeout: 240_000 });
    await expect(panel.getByRole('button')).toHaveCount(0);
    const [file] = await Promise.all([
      page.waitForEvent('download'),
      download.click(),
    ]);
    expect(file.suggestedFilename()).toBe(`${job.name}-r1-comfyui.safetensors`);
  } finally {
    await app.close();
  }
});
