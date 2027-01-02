// A Pipeline as `GET /api/finetuning/pipelines` lists it.
export type Pipeline = {
  id: number;
  name: string;
  owner: string;
  status: string;
  // Why it failed: a plain message or the last log lines.
  failure?: string | null;
  stages: string[];
  // Its place in line for the GPU while it waits, 1 being next.
  position: number | null;
  created_at: string;
  kubeflow_run_url: string | null;
  mlflow_run_url: string | null;
  // The best parameters its `sweep` Stage found, once it reported them.
  sweep?: SweepOutput | null;
};

export type SweepOutput = {
  parameters: Record<string, Record<string, unknown>>;
  objective: number;
};

// A benchmark of the catalog, as `GET /api/finetuning/benchmarks` lists it.
export type Benchmark = {
  name: string;
  category: string;
  description: string;
  licence: string;
  size_bytes: number;
};
