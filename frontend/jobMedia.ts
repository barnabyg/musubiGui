import { imageOnlyFamily } from './families';
import type { DatasetOption, Job } from './jobTypes';

// Unknown, missing or empty datasets still need review; never infer image-only from absence.
export function jobMedia(job: Job | null, datasets: DatasetOption[]) {
  if (job && imageOnlyFamily(job.family)) {
    const counts = job.datasets.map(
      (entry) =>
        datasets.find((dataset) => dataset.id === entry.dataset_id)?.counts,
    );
    return {
      images: counts.reduce((sum, count) => sum + (count?.images ?? 0), 0),
      videos: counts.reduce((sum, count) => sum + (count?.videos ?? 0), 0),
      // The model trains images only, whatever its datasets hold; Review rejects videos.
      imageOnly: true,
    };
  }
  const selected =
    job?.datasets.map((entry) =>
      datasets.find((dataset) => dataset.id === entry.dataset_id),
    ) ?? [];
  const images = selected.reduce(
    (sum, dataset) => sum + (dataset?.counts.images ?? 0),
    0,
  );
  const videos = selected.reduce(
    (sum, dataset) => sum + (dataset?.counts.videos ?? 0),
    0,
  );
  return {
    images,
    videos,
    imageOnly: selected.every(Boolean) && images > 0 && videos === 0,
  };
}

export type JobMedia = ReturnType<typeof jobMedia>;
