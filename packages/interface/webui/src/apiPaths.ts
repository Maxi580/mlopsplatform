// Route paths of the platform API; mirrors packages/core/src/mlp_core/api_paths.py.
export const LOGIN = "/auth/login";
export const LOGOUT = "/auth/logout";
export const VERIFY = "/auth/verify";
export const SCHEMA = "/schema";
export const BENCHMARKS = "/benchmarks";
export const SETTINGS = "/settings";
export const VALIDATE_PIPELINE = "/pipelines/validate";
export const DATASETS = "/datasets";
export const PIPELINES = "/pipelines";
export const pipelineById = (id: number) => `/pipelines/${id}`;
export const cancelPipeline = (id: number) => `${pipelineById(id)}/cancel`;
export const resumePipeline = (id: number) => `${pipelineById(id)}/resume`;
export const datasetVersions = (name: string) => `/datasets/${name}/versions`;
export const datasetVersion = (name: string, version: number) =>
  `/datasets/${name}/versions/${version}`;
export const datasetDownload = (name: string, version: number) =>
  `${datasetVersion(name, version)}/download`;
export const BASE_MODELS = "/base-models";
export const MODELS = "/models";
export const modelVersion = (name: string, version: number) =>
  `/models/${name}/versions/${version}`;
export const modelVersionFiles = (name: string, version: number) =>
  `${modelVersion(name, version)}/files`;
export const MODEL_UPLOADS = "/models/uploads";
export const modelUploadComplete = (id: string) => `/models/uploads/${id}/complete`;
export const STORAGE = "/storage";
export const GPU_RESERVED = "/gpus/reserved";
export const MODEL_CACHE = "/cache";
export const CHECKPOINTS = "/checkpoints";
export const checkpoint = (pipelineId: number, phaseIndex: number) =>
  `${CHECKPOINTS}/${pipelineId}/${phaseIndex}`;
export const ENDPOINTS = "/endpoints";
export const PREVIEW_ENDPOINT = "/endpoints/preview";
export const endpointByName = (name: string) => `/endpoints/${name}`;
export const stopEndpoint = (name: string) => `${endpointByName(name)}/stop`;
export const restartEndpoint = (name: string) => `${endpointByName(name)}/restart`;
export const refreshEndpointKey = (name: string) => `${endpointByName(name)}/refresh-key`;
export const endpointJudging = (name: string) => `${endpointByName(name)}/judging`;
export const endpointLog = (name: string) => `${endpointByName(name)}/log`;
export const modelCacheEntry = (reference: string) =>
  `${MODEL_CACHE}?reference=${encodeURIComponent(reference)}`;
export const endpointStats = (name: string) => `/endpoints/${name}/stats`;
export const endpointHistory = (name: string, span: string) =>
  `/endpoints/${name}/history?span=${span}`;
export const endpointRequests = (name: string, query: string) =>
  `/endpoints/${name}/requests${query ? `?${query}` : ""}`;
export const endpointRequest = (name: string, traceId: string) =>
  `/endpoints/${name}/requests/${traceId}`;
export const endpointProfile = (name: string) => `${endpointByName(name)}/profile`;
export const JUDGE = "/judge";
export const ROUTER = "/router";
export const REFRESH_ROUTER_KEY = "/router/key/refresh";
export const endpointHarnesses = (name: string) => `${endpointByName(name)}/harnesses`;
export const endpointDocuments = (name: string) => `${endpointByName(name)}/documents`;
export const endpointDocument = (name: string, document: string) =>
  `${endpointDocuments(name)}/${encodeURIComponent(document)}`;
export const HARNESSES = "/harnesses";
export const HARNESS_GUIDE = "/harnesses/guide";
export const HARNESS_TEMPLATE = "/harnesses/template";
export const harnessByName = (name: string) => `/harnesses/${name}`;
export const restoreHarness = (name: string) => `${harnessByName(name)}/restore`;
export const harnessFailedCalls = (name: string) => `${harnessByName(name)}/failed-calls`;
