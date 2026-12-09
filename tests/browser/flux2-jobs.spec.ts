import { expect, test } from '@playwright/test';
import { expectStartedRun, openRunTab, runWorkspace } from './runHarness';

test('FLUX.2 [dev] uses the image recipe from model settings through the final sample', async ({
  page,
}) => {
  const app = await runWorkspace({ flux2: true });
  try {
    const images = app.manifest.jobs.find((job) => job.family === 'flux2')!;
    await page.goto(`${app.url}/#/settings`);
    await page.getByText('Model component paths').click();
    for (const label of [
      'FLUX.2 [dev] DiT (flux2-dev.safetensors)',
      'FLUX.2 [dev] autoencoder (ae.safetensors)',
      'FLUX.2 [dev] Mistral 3 text encoder (first of 10 shards)',
    ])
      await expect(page.getByLabel(label, { exact: true })).not.toHaveValue('');

    await page.goto(`${app.url}/#/jobs`);
    await page
      .getByRole('button', { name: 'New FLUX.2 [dev] job', exact: true })
      .click();
    await expect(page.getByRole('combobox', { name: /^Recipe/ })).toHaveValue(
      'text-to-image',
    );
    const add = page.getByRole('combobox', { name: 'Add a dataset' });
    await expect(add).not.toContainText('WAN acceptance');
    await add.selectOption(images.dataset_id);
    await page
      .getByRole('button', { name: 'Add dataset', exact: true })
      .click();

    const tab = (name: string) =>
      page.getByRole('tab', { name, exact: true }).click();
    const field = (name: string) => page.getByLabel(name, { exact: true });
    await tab('Dataset preparation');
    await expect(field('Default training width')).toHaveValue('1024');
    await expect(field('Default training height')).toHaveValue('1024');
    await expect(field('Frames')).toHaveCount(0);
    await expect(field('Enable bucketing')).toBeChecked();

    await tab('Training');
    await expect(field('LoRA rank')).toHaveValue('8');
    await expect(field('LoRA alpha')).toHaveValue('8');
    await expect(field('Timestep strategy')).toHaveValue('flux2_shift');
    await expect(field('Sigmoid scale')).toHaveCount(0);
    await field('Training steps').fill('2');

    await tab('Advanced');
    const swap = field('Blocks to swap');
    await expect(swap).toHaveValue('29');
    await swap.fill('30');
    await expect(swap).toHaveAttribute('aria-invalid', 'true');
    await swap.fill('29');

    await tab('Samples');
    await field('Generate a final sample').check();
    await expect(field('Sample duration (seconds)')).toHaveCount(0);
    await expect(field('Sample inference steps')).toHaveValue('50');
    await expect(field('Sample guidance')).toHaveValue('4');
    await field('Sample guidance').fill('3.5');
    await field('Sample prompt').fill('A monochrome fractal.');
    await page
      .getByRole('button', { name: 'Review configuration', exact: true })
      .click();
    await expect(
      page.getByRole('region', { name: 'Configuration review' }),
    ).toContainText('Review passed', { timeout: 240_000 });
    await page
      .getByRole('button', { name: 'Prepare and start', exact: true })
      .click();
    await expectStartedRun(page);
    await expect(
      page.getByText('State: Completed', { exact: true }),
    ).toBeVisible({ timeout: 240_000 });
    await openRunTab(page, 'samples');
    await page
      .getByRole('button', { name: 'sample.png · available', exact: true })
      .click();
    await expect(
      page.getByAltText('Sample sample.png', { exact: true }),
    ).toBeVisible();
  } finally {
    await app.close();
  }
});
