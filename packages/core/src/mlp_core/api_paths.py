# Route paths of the platform API, shared by the API, the CLI, the Stages and the Endpoint Proxy.
HEALTH = "/health"
SETTINGS = "/api/settings"
GPU = "/api/gpu"

# Login, and what Traefik asks before it forwards a request.
LOGIN = "/auth/login"
LOGOUT = "/auth/logout"
VERIFY = "/auth/verify"
# Whether a request carries the Endpoint Key of the Endpoint it goes to.
VERIFY_ENDPOINT_KEY = "/auth/verify-endpoint-key"
# Whether a Router request carries the Router Key, while the Router is on.
VERIFY_ROUTER_KEY = "/auth/verify-router-key"

# Finetuning
SCHEMA = "/api/finetuning/schema"
BENCHMARKS = "/api/finetuning/benchmarks"
PIPELINES = "/api/finetuning/pipelines"
VALIDATE_PIPELINE = "/api/finetuning/pipelines/validate"
PIPELINE = "/api/finetuning/pipelines/{id}"
CANCEL_PIPELINE = "/api/finetuning/pipelines/{id}/cancel"
RESUME_PIPELINE = "/api/finetuning/pipelines/{id}/resume"
# Only the Pipeline's own steps call these, with the step token from its Secret.
DISTILL_PIPELINE = "/api/finetuning/pipelines/{id}/distill"
SWEEP_PIPELINE = "/api/finetuning/pipelines/{id}/sweep"
STEP_PATHS = (DISTILL_PIPELINE, SWEEP_PIPELINE)
DATASETS = "/api/finetuning/datasets"
DATASET_VERSIONS = "/api/finetuning/datasets/{name}/versions"
DATASET_VERSION = "/api/finetuning/datasets/{name}/versions/{version}"
DATASET_DOWNLOAD = "/api/finetuning/datasets/{name}/versions/{version}/download"
MODELS = "/api/finetuning/models"
MODEL_VERSION = "/api/finetuning/models/{name}/versions/{version}"
MODEL_VERSION_FILES = "/api/finetuning/models/{name}/versions/{version}/files"
MODEL_UPLOADS = "/api/finetuning/models/uploads"
MODEL_UPLOAD_COMPLETE = "/api/finetuning/models/uploads/{id}/complete"
CHECKPOINTS = "/api/finetuning/checkpoints"
CHECKPOINT = "/api/finetuning/checkpoints/{pipeline_id}/{phase_index}"
BASE_MODELS = "/api/finetuning/base-models"
MODEL_CACHE = "/api/finetuning/cache"
STORAGE = "/api/finetuning/storage"

# Serving
ENDPOINTS = "/api/serving/endpoints"
PREVIEW_ENDPOINT = "/api/serving/endpoints/preview"
ENDPOINT = "/api/serving/endpoints/{name}"
STOP_ENDPOINT = "/api/serving/endpoints/{name}/stop"
RESTART_ENDPOINT = "/api/serving/endpoints/{name}/restart"
REFRESH_ENDPOINT_KEY = "/api/serving/endpoints/{name}/refresh-key"
ENDPOINT_STATS = "/api/serving/endpoints/{name}/stats"
ENDPOINT_HISTORY = "/api/serving/endpoints/{name}/history"
ENDPOINT_LOG = "/api/serving/endpoints/{name}/log"
ENDPOINT_REQUESTS = "/api/serving/endpoints/{name}/requests"
ENDPOINT_REQUEST = "/api/serving/endpoints/{name}/requests/{trace_id}"
ENDPOINT_PROFILE = "/api/serving/endpoints/{name}/profile"
ENDPOINT_JUDGING = "/api/serving/endpoints/{name}/judging"
ENDPOINT_HARNESSES = "/api/serving/endpoints/{name}/harnesses"
ENDPOINT_DOCUMENTS = "/api/serving/endpoints/{name}/documents"
ENDPOINT_DOCUMENT = "/api/serving/endpoints/{name}/documents/{document}"
# Under an Endpoint's own URL and opened by its Endpoint Key; its route goes to the API.
ENDPOINT_FEEDBACK = "/serving/{uuid}/v1/feedback"
HARNESSES = "/api/serving/harnesses"
HARNESS_GUIDE = "/api/serving/harnesses/guide"
HARNESS_TEMPLATE = "/api/serving/harnesses/template"
HARNESS = "/api/serving/harnesses/{name}"
RESTORE_HARNESS = "/api/serving/harnesses/{name}/restore"
HARNESS_FAILED_CALLS = "/api/serving/harnesses/{name}/failed-calls"
ROUTER = "/api/serving/router"
REFRESH_ROUTER_KEY = "/api/serving/router/key/refresh"
JUDGE = "/api/serving/judge"
# Only the Endpoint Proxy calls these, with the internal token: every Document's text, the running
# Endpoints the Router chooses from, and its Harness calls.
ENDPOINT_DOCUMENT_TEXTS = "/api/serving/endpoints/{name}/document-texts"
ROUTER_CANDIDATES = "/api/serving/router/candidates"
HARNESS_CALLS = "/api/serving/harness-calls"
