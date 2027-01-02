// Route paths of the platform API; mirrors packages/core/src/mlp_core/api_paths.py.
export const LOGIN = "/auth/login";
export const LOGOUT = "/auth/logout";
export const VERIFY = "/auth/verify";
export const SCHEMA = "/api/finetuning/schema";
export const BENCHMARKS = "/api/finetuning/benchmarks";
export const SETTINGS = "/api/settings";
export const VALIDATE_PIPELINE = "/api/finetuning/pipelines/validate";
export const DATASETS = "/api/finetuning/datasets";
export const PIPELINES = "/api/finetuning/pipelines";
export const pipelineById = (id: number) => `/api/finetuning/pipelines/${id}`;
export const cancelPipeline = (id: number) => `${pipelineById(id)}/cancel`;
export const resumePipeline = (id: number) => `${pipelineById(id)}/resume`;
export const datasetVersions = (name: string) => `/api/finetuning/datasets/${name}/versions`;
export const datasetVersion = (name: string, version: number) =>
  `/api/finetuning/datasets/${name}/versions/${version}`;
export const datasetDownload = (name: string, version: number) =>
  `${datasetVersion(name, version)}/download`;
export const BASE_MODELS = "/api/finetuning/base-models";
export const MODELS = "/api/finetuning/models";
export const modelVersion = (name: string, version: number) =>
  `/api/finetuning/models/${name}/versions/${version}`;
export const modelVersionFiles = (name: string, version: number) =>
  `${modelVersion(name, version)}/files`;
export const MODEL_UPLOADS = "/api/finetuning/models/uploads";
export const modelUploadComplete = (id: string) => `/api/finetuning/models/uploads/${id}/complete`;
export const STORAGE = "/api/finetuning/storage";
export const GPU = "/api/gpu";
export const MODEL_CACHE = "/api/finetuning/cache";
export const CHECKPOINTS = "/api/finetuning/checkpoints";
export const checkpoint = (pipelineId: number, phaseIndex: number) =>
  `${CHECKPOINTS}/${pipelineId}/${phaseIndex}`;
export const ENDPOINTS = "/api/serving/endpoints";
export const PREVIEW_ENDPOINT = "/api/serving/endpoints/preview";
export const endpointByName = (name: string) => `/api/serving/endpoints/${name}`;
export const stopEndpoint = (name: string) => `${endpointByName(name)}/stop`;
export const restartEndpoint = (name: string) => `${endpointByName(name)}/restart`;
export const refreshEndpointKey = (name: string) => `${endpointByName(name)}/refresh-key`;
export const endpointJudging = (name: string) => `${endpointByName(name)}/judging`;
export const endpointLog = (name: string) => `${endpointByName(name)}/log`;
export const modelCacheEntry = (reference: string) =>
  `${MODEL_CACHE}?reference=${encodeURIComponent(reference)}`;
export const endpointStats = (name: string) => `${endpointByName(name)}/stats`;
export const endpointHistory = (name: string, span: string) =>
  `${endpointByName(name)}/history?span=${span}`;
export const endpointRequests = (name: string, query: string) =>
  `${endpointByName(name)}/requests${query ? `?${query}` : ""}`;
export const endpointRequest = (name: string, traceId: string) =>
  `${endpointByName(name)}/requests/${traceId}`;
export const endpointProfile = (name: string) => `${endpointByName(name)}/profile`;
export const JUDGE = "/api/serving/judge";
export const ROUTER = "/api/serving/router";
export const REFRESH_ROUTER_KEY = "/api/serving/router/key/refresh";
export const endpointHarnesses = (name: string) => `${endpointByName(name)}/harnesses`;
export const endpointDocuments = (name: string) => `${endpointByName(name)}/documents`;
export const endpointDocument = (name: string, document: string) =>
  `${endpointDocuments(name)}/${encodeURIComponent(document)}`;
export const HARNESSES = "/api/serving/harnesses";
export const HARNESS_GUIDE = "/api/serving/harnesses/guide";
export const HARNESS_TEMPLATE = "/api/serving/harnesses/template";
export const harnessByName = (name: string) => `/api/serving/harnesses/${name}`;
export const restoreHarness = (name: string) => `${harnessByName(name)}/restore`;
export const harnessFailedCalls = (name: string) => `${harnessByName(name)}/failed-calls`;
