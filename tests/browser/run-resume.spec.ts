import { test, expect } from '@playwright/test';
import { readdir, rm, unlink } from 'node:fs/promises';
import path from 'node:path';
import { exists, runResume, runWorkspace, type RunRecord } from './runHarness';

test('backend interruption retains GPU ownership and offers explicit recovery without duplicate training', async ({
  page,
}) => {
  const app = await runWorkspace();
  try {
    const job = app.manifest.jobs[0];
    const saved = (await (
      await fetch(`${app.url}/api/jobs/${job.id}`)
    ).json()) as {
      name: string;
      family: string;
      datasets: unknown[];
      revision: number;
      config: Record<string, unknown>;
    };
    await fetch(`${app.url}/api/jobs/${job.id}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        ...saved,
        version: undefined,
        id: undefined,
        config: { ...saved.config, steps: 50 },
      }),
    });
    await page.goto(app.url);
    await page.getByRole('button', { name: 'Jobs', exact: true }).click();
    await page
      .getByRole('button', { name: `${job.name} · WAN · r2`, exact: true })
      .click();
    await page
      .getByRole('button', { name: 'Review configuration', exact: true })
      .click();
    await page
      .getByRole('button', { name: 'Prepare only', exact: true })
      .click();
    await expect(
      page.getByText('State: Ready to start', { exact: true }),
    ).toBeVisible({ timeout: 240_000 });
    await page
      .getByRole('button', { name: 'Start training', exact: true })
      .click();
    await expect(
      page.getByText('State: Training', { exact: true }),
    ).toBeVisible();
    await expect(page.getByLabel('Run logs')).toContainText(
      'SYNTHETIC ACCEPTANCE FIXTURE: train',
    );
    await app.crash();
    await app.start();
    await page.reload();
    await page.getByRole('button', { name: 'Runs', exact: true }).click();
    await page
      .getByRole('button', { name: `${job.name} · WAN · r2`, exact: true })
      .click();
    await expect(
      page.getByText('State: Needs recovery', { exact: true }),
    ).toBeVisible();
    expect(await app.records()).toHaveLength(1);
    await page
      .getByRole('button', { name: 'Terminate recovered work', exact: true })
      .click();
    await page
      .getByRole('dialog')
      .getByRole('button', { name: 'Terminate recovered work' })
      .click();
    await expect(
      page.getByText('State: Interrupted', { exact: true }),
    ).toBeVisible();
    await page.getByRole('button', { name: 'Back to runs' }).click();
    await expect(page.getByRole('status')).toHaveText('GPU available');
  } finally {
    await app.close();
  }
});

test('Resume uses the most recent saved state without opening the list', async ({
  page,
}) => {
  const app = await runWorkspace();
  try {
    const job = app.manifest.jobs[0];
    const original = (await app.post('/api/runs/prepare', {
      job_id: job.id,
      start: true,
    })) as RunRecord;
    const originalUrl = `${app.url}/#/runs/${original.id}`;
    await page.goto(originalUrl);
    await expect(
      page.getByText('State: Completed', { exact: true }),
    ).toBeVisible({ timeout: 240_000 });

    const panel = runResume(page);
    const resume = page.getByRole('button', { name: 'Resume', exact: true });
    await expect(resume).toHaveCount(1);
    await resume.click();
    const target = panel.getByLabel('Train until step');
    const savedStep = Number(await target.inputValue());
    await expect(panel.getByText(/^Selected save/)).toContainText(
      `Optimizer step ${savedStep}`,
    );
    await expect(panel).toContainText(
      `Choose a whole-number step after ${savedStep}`,
    );
    const review = panel.getByRole('button', { name: 'Review resume' });
    await expect(review).toBeDisabled();
    expect(await app.records()).toHaveLength(1);

    await target.fill(String(savedStep + 1));
    await review.click();
    await expect(panel.getByLabel('Saved state')).toBeHidden();
    const dialog = page.getByRole('dialog');
    await expect(dialog).toContainText(`saved step ${savedStep}`);
    await dialog
      .getByRole('button', { name: 'Restore as new segment' })
      .click();
    await expect(page).not.toHaveURL(originalUrl);
    await expect(
      page.getByText('State: Completed', { exact: true }),
    ).toBeVisible({ timeout: 240_000 });
    const segment = (await app.records()).find(
      (run) => run.id !== original.id,
    )!;
    const detail = await (
      await fetch(`${app.url}/api/runs/${segment.id}`)
    ).json();
    expect(detail.resume_of).toBe(original.id);
    expect(detail.job.revision).toBe(original.job.revision);
    expect(detail.segment).toMatchObject({
      step_offset: savedStep,
      target_steps: savedStep + 1,
      additional_steps: 1,
    });

    await page.goto(originalUrl);
    await resume.click();
    await panel.getByText('Choose an earlier save').click();
    await expect(
      panel
        .getByLabel('Saved state')
        .getByRole('option', { name: /^Optimizer step 1 ·/ }),
    ).toBeAttached();
  } finally {
    await app.close();
  }
});

test('a stopped Run resumes saved optimizer state through the UI after a backend restart', async ({
  page,
}) => {
  const app = await runWorkspace();
  try {
    const job = app.manifest.jobs[0];
    const saved = await (await fetch(`${app.url}/api/jobs/${job.id}`)).json();
    const updated = await fetch(`${app.url}/api/jobs/${job.id}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        ...saved,
        version: undefined,
        id: undefined,
        config: { ...saved.config, steps: 50, save_every: 1, save_state: true },
      }),
    });
    expect(updated.ok).toBeTruthy();
    const original = (await app.post('/api/runs/prepare', {
      job_id: job.id,
    })) as RunRecord;
    await page.goto(`${app.url}/#/runs/${original.id}`);
    await expect(
      page.getByText('State: Ready to start', { exact: true }),
    ).toBeVisible({ timeout: 240_000 });
    await page
      .getByRole('button', { name: 'Start training', exact: true })
      .click();
    // Wait for an actual periodic saved state before stopping; Stop need not save.
    await expect
      .poll(
        async () => {
          const stateFolder = path.join(original.directory, 'state');
          const folders = await readdir(stateFolder).catch(() => []);
          const complete = await Promise.all(
            folders
              .filter((name) => name.endsWith('-state'))
              .map((name) =>
                exists(path.join(stateFolder, name, 'scheduler.bin')),
              ),
          );
          return complete.filter(Boolean).length >= 3;
        },
        { timeout: 240_000 },
      )
      .toBeTruthy();
    const outputsUrl = `${app.url}/api/runs/${original.id}/outputs`;
    const outputs = (await (await page.request.get(outputsUrl)).json()) as {
      outputs: { name: string; status: string }[];
    };
    const discarded = outputs.outputs.find((item) =>
      item.name.endsWith('-step00000001.safetensors'),
    )!;
    expect(discarded.status).toBe('available');
    await unlink(path.join(original.directory, discarded.name));
    const stateName = discarded.name.replace('.safetensors', '-state');
    await rm(path.join(original.directory, 'state', stateName), {
      recursive: true,
    });
    await page.getByRole('button', { name: 'Stop now', exact: true }).click();
    // Stop now says what it loses; Save and stop would keep it.
    await expect(page.getByRole('dialog')).toContainText(
      'trained since the last save',
    );
    await page
      .getByRole('dialog')
      .getByRole('button', { name: 'Stop now' })
      .click();
    await expect(page.getByText('State: Stopped', { exact: true })).toBeVisible(
      { timeout: 240_000 },
    );
    await app.crash();
    await app.start();
    await page.reload();
    const rescanned = await (await page.request.get(outputsUrl)).json();
    expect(rescanned.outputs).toContainEqual(
      expect.objectContaining({
        name: discarded.name,
        status: 'missing',
        error: null,
      }),
    );
    await expect(page.getByText(discarded.name, { exact: false })).toHaveCount(
      0,
    );
    const resume = runResume(page);
    await expect(
      page.getByRole('button', { name: 'Resume', exact: true }),
    ).toHaveCount(1);
    await resume.getByRole('button', { name: 'Resume', exact: true }).click();
    await resume.getByText('Choose an earlier save').click();
    const picker = resume.getByLabel('Saved state');
    await expect(
      picker.getByRole('option', { name: /^Optimizer step 1 ·/ }),
    ).toHaveCount(0);
    const early = picker.getByRole('option', { name: /^Optimizer step 2 ·/ });
    await picker.selectOption((await early.getAttribute('value'))!);
    const review = resume.getByRole('button', { name: 'Review resume' });
    const target = resume.getByLabel('Train until step');
    await target.fill('2');
    await expect(review).toBeDisabled();
    await expect(resume).toContainText('Choose a whole-number step after 2');
    await target.fill('3');
    await review.click();
    const dialog = page.getByRole('dialog');
    await expect(dialog).toContainText(
      'Training continues from saved step 2 until step 3',
    );
    await expect(dialog).toContainText('The data order restarts.');
    await dialog
      .getByRole('button', { name: 'Restore as new segment', exact: true })
      .click();
    await expect(
      page.getByText('State: Completed', { exact: true }),
    ).toBeVisible({ timeout: 240_000 });
    // Progress continues the original numbering up to the chosen total.
    await expect(page.getByText('Step 3/3', { exact: true })).toBeVisible();
    const records = await app.records();
    const segment = records.find((run) => run.id !== original.id)!;
    const detail = await (
      await fetch(`${app.url}/api/runs/${segment.id}`)
    ).json();
    expect(detail.resume_of).toBe(original.id);
    expect(detail.segment).toMatchObject({
      target_steps: 3,
      step_offset: 2,
      additional_steps: 1,
    });
    const segmentCheckpoints = await readdir(detail.directory);
    // The interval save repeated the final save at step 3.
    expect(detail.removed_duplicates).toEqual(
      expect.arrayContaining([expect.stringMatching(/-step00000003-state$/)]),
    );
    expect(
      segmentCheckpoints.filter((name) => name.includes('-step00000002')),
    ).toEqual([]);
    const states = await (
      await fetch(`${app.url}/api/runs/${segment.id}/states`)
    ).json();
    expect(
      states.some(
        (state: { valid: boolean; optimizer_step: number }) =>
          state.valid && state.optimizer_step === 3,
      ),
    ).toBeTruthy();
    await app.crash();
    await app.start();
    const persisted = await (
      await fetch(`${app.url}/api/runs/${segment.id}`)
    ).json();
    expect(persisted.resume_of).toBe(original.id);
    expect(persisted.status).toBe('completed');
    expect(
      (await app.records()).find((run) => run.id === original.id)?.status,
    ).toBe('stopped');

    // A Run without saved state explains how to make future Runs resumable.
    const currentJob = await (
      await fetch(`${app.url}/api/jobs/${job.id}`)
    ).json();
    const withoutState = await fetch(`${app.url}/api/jobs/${job.id}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        ...currentJob,
        version: undefined,
        id: undefined,
        config: { ...saved.config, steps: 2, save_state: false },
      }),
    });
    expect(withoutState.ok).toBeTruthy();
    const fresh = (await app.post('/api/runs/prepare', {
      job_id: job.id,
    })) as RunRecord;
    await page.goto(`${app.url}/#/runs/${fresh.id}`);
    await expect(
      page.getByText('State: Ready to start', { exact: true }),
    ).toBeVisible({ timeout: 240_000 });
    await page
      .getByRole('button', { name: 'Start training', exact: true })
      .click();
    await expect(
      page.getByText('State: Completed', { exact: true }),
    ).toBeVisible({ timeout: 240_000 });
    await resume.getByRole('button', { name: 'Resume', exact: true }).click();
    await expect(resume.getByRole('status')).toContainText(
      'No valid saved optimizer state found',
    );
    await expect(
      resume.getByRole('button', { name: 'Review resume' }),
    ).toHaveCount(0);
    expect(await app.records()).toHaveLength(3);
  } finally {
    await app.close();
  }
});

test('a gracefully stopped revision can be prepared and started again', async ({
  page,
}) => {
  const app = await runWorkspace();
  try {
    const job = app.manifest.jobs[0];
    const saved = (await (
      await fetch(`${app.url}/api/jobs/${job.id}`)
    ).json()) as {
      name: string;
      family: string;
      datasets: unknown[];
      revision: number;
      config: Record<string, unknown>;
    };
    await fetch(`${app.url}/api/jobs/${job.id}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        ...saved,
        version: undefined,
        id: undefined,
        config: { ...saved.config, steps: 50 },
      }),
    });
    const prepare = async () => {
      await page.getByRole('button', { name: 'Jobs', exact: true }).click();
      await page
        .getByRole('button', { name: `${job.name} · WAN · r2`, exact: true })
        .click();
      await page
        .getByRole('button', { name: 'Review configuration', exact: true })
        .click();
      await page
        .getByRole('button', { name: 'Prepare only', exact: true })
        .click();
    };
    await page.goto(app.url);
    await prepare();
    await expect(
      page.getByText('State: Ready to start', { exact: true }),
    ).toBeVisible({ timeout: 240_000 });
    await page
      .getByRole('button', { name: 'Start training', exact: true })
      .click();
    await expect(page.getByLabel('Run logs')).toContainText(
      'SYNTHETIC ACCEPTANCE FIXTURE: train',
    );
    await page.getByRole('button', { name: 'Stop now', exact: true }).click();
    await page
      .getByRole('dialog')
      .getByRole('button', { name: 'Stop now' })
      .click();
    await expect(page.getByText('State: Stopped', { exact: true })).toBeVisible(
      { timeout: 240_000 },
    );
    const stopped = (await app.records()).find((run) => run.job.id === job.id)!;

    // The stopped run no longer blocks preparing the same revision.
    await prepare();
    await expect(
      page.getByText('State: Ready to start', { exact: true }),
    ).toBeVisible({ timeout: 240_000 });
    const fresh = (await app.records()).find(
      (run) => run.job.id === job.id && run.id !== stopped.id,
    )!;
    expect(fresh.fingerprint).toBe(stopped.fingerprint);
    expect(
      fresh.stages.find((stage) => stage.name === 'latent_cache')?.status,
    ).toBe('reused');

    // Preparing again returns the new run and says so on the Jobs screen.
    await prepare();
    await expect(
      page.getByText(
        /already has a Run with the same inputs \(Ready to start\)/,
      ),
    ).toBeVisible();
    await page
      .getByRole('button', { name: 'Open existing run', exact: true })
      .click();
    await expect(
      page.getByText('State: Ready to start', { exact: true }),
    ).toBeVisible();
    expect(
      (await app.records()).filter((run) => run.job.id === job.id),
    ).toHaveLength(2);
    await page
      .getByRole('button', { name: 'Start training', exact: true })
      .click();
    await expect(page.getByLabel('Run logs')).toContainText(
      'SYNTHETIC ACCEPTANCE FIXTURE: train',
    );
    await page
      .getByRole('button', { name: 'Force terminate', exact: true })
      .click();
    await page
      .getByRole('dialog')
      .getByRole('button', { name: 'Force terminate' })
      .click();
    await expect(
      page.getByText('State: Stopped', { exact: true }),
    ).toBeVisible();
    await expect(
      page
        .getByRole('list', { name: 'Run stages' })
        .getByRole('listitem')
        .nth(1),
    ).toContainText('TrainingStopped');
    await page.getByRole('button', { name: 'Back to runs' }).click();
    await expect(page.getByRole('status')).toHaveText('GPU available');
  } finally {
    await app.close();
  }
});
