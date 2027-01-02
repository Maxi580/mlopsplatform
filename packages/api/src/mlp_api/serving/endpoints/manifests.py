from mlp_api.serving.endpoints.endpoint_model import EndpointModel
from mlp_api.serving.endpoints.environment import EndpointEnvironment
from mlp_core import api_paths, config
from mlp_core.endpoint_spec import EndpointSpec, vllm_args


def endpoint_manifests(
    name: str,
    endpoint_uuid: str,
    spec: EndpointSpec,
    model: EndpointModel,
    gpu_request: int,
    object_store_size: str,
    environment: EndpointEnvironment,
    traces_experiment_id: str | None,
    routed: bool = True,
) -> dict[str, dict]:
    """The Endpoint's Deployment, Service and, if routed, Traefik route, by kind."""
    object_name = config.ENDPOINT_OBJECT_NAME.format(name=name)
    labels = {config.ENDPOINT_LABEL: name}
    metadata = {"name": object_name, "namespace": environment.namespace, "labels": labels}
    # Kueue starts the Deployment's pod once its GPU Share fits.
    queued = {**metadata, "labels": {**labels, config.QUEUE_NAME_LABEL: environment.gpu_queue}}
    store_env = object_store_env(environment)
    models = {"name": "models", "mountPath": config.ENDPOINT_MODEL_DIRECTORY}

    # 1. Before vLLM starts: the Base Models into the Model Cache, and what vLLM can't
    # stream onto the pod's disk.
    init_containers = []
    if model.base_models:
        references = ",".join(model.base_models)
        init_containers.append(
            {
                "name": "fetch",
                "image": environment.gpu_image,
                "command": ["mlp-stage", "fetch", object_store_size, references],
                "env": store_env,
            }
        )
    if model.downloads:
        files = [f"{source}={directory}" for source, directory in model.downloads.items()]
        init_containers.append(
            {
                "name": "download",
                "image": environment.gpu_image,
                "command": ["mlp-stage", "download", *files],
                "env": store_env,
                "volumeMounts": [models],
            }
        )

    # 2. vLLM, offline, on its GPU Share; it reports ready once the model is loaded.
    args = vllm_args(spec, model.vllm, name, spec.speculative)
    env = {"HF_HUB_OFFLINE": "1"}
    if traces_experiment_id is not None:
        args.append(f"--otlp-traces-endpoint={environment.mlflow_url}{config.REQUEST_TRACES_PATH}")
        header = f"{config.REQUEST_TRACES_EXPERIMENT_HEADER}={traces_experiment_id}"
        env |= {
            "OTEL_EXPORTER_OTLP_TRACES_PROTOCOL": config.REQUEST_TRACES_PROTOCOL,
            "OTEL_EXPORTER_OTLP_TRACES_HEADERS": header,
            "OTEL_SERVICE_NAME": name,
        }
    vllm = {
        "name": "vllm",
        "image": environment.gpu_image,
        "command": ["vllm", "serve"],
        "args": args,
        "env": [*plain_env(env), *store_env],
        "ports": [{"containerPort": config.VLLM_PORT}],
        "resources": {"limits": {config.GPU_RESOURCE: gpu_request}},
        "readinessProbe": {"httpGet": {"path": "/health", "port": config.VLLM_PORT}},
        "volumeMounts": [models, {"name": "shm", "mountPath": "/dev/shm"}],
    }
    deployment = {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": queued,
        "spec": {
            "replicas": 1,
            # A new pod might wait for the GPU Share the old one holds.
            "strategy": {"type": "Recreate"},
            "selector": {"matchLabels": labels},
            "template": {
                "metadata": {"labels": labels},
                "spec": {
                    "initContainers": init_containers,
                    "containers": [vllm],
                    "volumes": [
                        {"name": "models", "emptyDir": {}},
                        # vLLM's workers share tensors through it.
                        {"name": "shm", "emptyDir": {"medium": "Memory"}},
                    ],
                },
            },
        },
    }

    # 3. The Service, and the route behind the Endpoint Key through the Endpoint Proxy, which the
    # key check tells to go to the Service, with the URL prefix stripped.
    service = {
        "apiVersion": "v1",
        "kind": "Service",
        "metadata": metadata,
        "spec": {"selector": labels, "ports": [{"port": config.VLLM_PORT}]},
    }
    path = config.ENDPOINT_PATH_PREFIX.format(uuid=endpoint_uuid)
    feedback_path = api_paths.ENDPOINT_FEEDBACK.format(uuid=endpoint_uuid)
    route = {
        "apiVersion": "traefik.io/v1alpha1",
        "kind": "IngressRoute",
        "metadata": metadata,
        "spec": {
            "entryPoints": ["websecure"],
            "tls": {},
            "routes": [
                # Feedback goes to the API, behind the same key; the longer rule wins.
                {
                    "kind": "Rule",
                    "match": f"Path(`{feedback_path}`)",
                    "middlewares": [{"name": config.ENDPOINT_ROUTE_MIDDLEWARES[0]}],
                    "services": [config.ENDPOINT_FEEDBACK_SERVICE],
                },
                {
                    "kind": "Rule",
                    "match": f"PathPrefix(`{path}`)",
                    "middlewares": [{"name": m} for m in config.ENDPOINT_ROUTE_MIDDLEWARES],
                    "services": [config.ENDPOINT_PROXY_SERVICE],
                },
            ],
        },
    }
    return {"deployment": deployment, "service": service, **({"route": route} if routed else {})}


def object_store_env(environment: EndpointEnvironment) -> list[dict]:
    """What fetch, download and vLLM's streamer reach the object store with."""
    values = {
        "AWS_ENDPOINT_URL": environment.object_store_url,
        "S3_BUCKET": environment.object_store_bucket,
        **config.STREAMER_ENV,
    }
    keys = config.PLATFORM_OBJECT_STORE_SECRET_ENV_VARS.items()
    return [*plain_env(values), *(secret_env(variable, key) for key, variable in keys)]


def plain_env(values: dict[str, str]) -> list[dict]:
    return [{"name": variable, "value": value} for variable, value in values.items()]


def secret_env(variable: str, key: str) -> dict:
    secret = {"name": config.PLATFORM_CREDENTIALS_SECRET, "key": key}
    return {"name": variable, "valueFrom": {"secretKeyRef": secret}}
