// What `GET /api/finetuning/datasets`, `GET /api/finetuning/models`, `GET /api/finetuning/storage`,
// `GET /api/finetuning/cache`, `GET /api/finetuning/checkpoints` and the model upload routes answer.
export type Dataset = {
  name: string;
  versions: { version: number; size_bytes: number; row_format: string }[];
};

export type RegisteredModel = {
  name: string;
  versions: {
    version: number;
    size_bytes: number;
    tags: Record<string, string>;
    // Null for an uploaded version, or once its Pipeline is deleted or has no MLflow Run yet.
    pipeline_mlflow_run_url: string | null;
  }[];
};

export type Storage = {
  buckets: { name: string; size_bytes: number }[];
  capacity_bytes: number;
};

// A Phase's newest Checkpoint, kept after its Pipeline failed or was cancelled.
export type Checkpoint = {
  pipeline_id: number;
  // Unknown once its Pipeline's row is gone.
  pipeline_name: string | null;
  phase_index: number;
  size_bytes: number;
};

export type CacheEntry = {
  kind: "base_model" | "benchmark";
  reference: string;
  size_bytes: number;
  fetched_at: string;
};

export type ModelVersionFile = { path: string; size_bytes: number; url: string };

export type StartedModelUpload = {
  id: string;
  part_size_bytes: number;
  files: { path: string; part_urls: string[] }[];
};

export type NewModelVersion = { name: string; version: number };
