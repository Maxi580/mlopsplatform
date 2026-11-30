import tempfile
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import select, update

from mlp_api.auth.session import issue_step_token
from mlp_api.datasets.registry import delete_dataset_version, list_datasets, upload_dataset_version
from mlp_api.endpoints.lifecycle import delete_endpoint, list_endpoints, stop_endpoint
from mlp_api.gpu_usage.machines import find_gpu
from mlp_api.harnesses.registry import delete_harness, list_harnesses
from mlp_api.judge.settings import judge_settings
from mlp_api.model_cache.downloads import preview_downloads
from mlp_api.model_cache.janitor import make_room_for_downloads
from mlp_api.models.registry import delete_model_version
from mlp_api.models.uploads import upload_model_directory
from mlp_api.pipelines.compiler import compile_smoke_test
from mlp_api.pipelines.hugging_face import pin_base_model
from mlp_api.pipelines.lifecycle import (
    create_pipeline,
    kubeflow_run_url,
    pipeline,
    pipeline_secret_name,
    set_pipeline,
    unfinished,
)
from mlp_api.pipelines.pipeline_request import validate_pipeline_request
from mlp_api.router.settings import router_settings
from mlp_api.smoke_tests.cases import (
    SmokeTestSelection,
    evaluate_case_request,
    evaluate_cases,
    finetune_case_request,
    finetune_cases,
    quantize_case_request,
    quantize_cases,
    run_order,
    serving_cases,
    speculate_case_request,
    speculate_cases,
)
from mlp_api.smoke_tests.judge_case import restore_judging
from mlp_api.smoke_tests.router_case import restore_router
from mlp_core import config
from mlp_core.pipeline_request.references import model_reference, split_base_model_reference
from mlp_core.pipeline_request.schema import PipelineRequest

is_smoke_test = pipeline.c.cases.is_not(None)


def start_smoke_test(state, selection: SmokeTestSelection) -> dict:
    """The started Smoke Test's ID, name and run link; ValueError while one runs."""
    engine = state.engine
    # 1. One Smoke Test at a time.
    with engine.connect() as connection:
        running = connection.execute(select(pipeline).where(is_smoke_test, unfinished)).first()
    if running is not None:
        raise ValueError(f"Smoke Test {running.name} (#{running.id}) is still running")

    # 2. Its Pipeline, whose name prefixes all it creates; the reconciler cleans up after it.
    name = datetime.now(UTC).strftime(config.SMOKE_TEST_NAME)
    trainings = finetune_cases(selection)
    quantizations = quantize_cases(selection, trainings)
    speculations = speculate_cases(selection)
    evaluations = evaluate_cases(selection, trainings)
    order = run_order(selection.sandbox, trainings, quantizations, speculations, evaluations)
    cases = dict.fromkeys(order, "pending")
    pipeline_id = create_pipeline(engine, name, {}, cases=cases)

    try:
        # 3. The Base Model, pinned to a commit, and the benchmarks, with room in the Model Cache.
        base_model = pin_base_model(state.hugging_face, config.SMOKE_TEST_BASE_MODEL, None)
        benchmarks = dict.fromkeys(
            benchmark
            for case in evaluations
            for benchmark in config.SMOKE_TEST_EVALUATE_CASES[case].get("benchmarks", [])
        )
        fetched = [base_model, *benchmarks]
        make_room_for_downloads(state, preview_downloads(state, fetched, None)["download_bytes"])

        # 4. The bundled Datasets and the tiny model, uploaded the normal way.
        bundled = {phase["algorithm"] for phases, _ in trainings.values() for phase in phases}
        if config.SMOKE_TEST_DISTILL_CASE in trainings:
            bundled.add("distill")
        if quantizations:
            bundled.add("calibration")
        if speculations:
            bundled.add("sft")
        for dataset in bundled:
            path = config.SMOKE_TEST_DATASETS_DIRECTORY / f"{dataset}.jsonl"
            upload_dataset_version(engine, state.object_store, f"{name}-{dataset}", path)
        starting_models = dict.fromkeys(trainings, {"base_model": base_model})
        uploaded = None
        if config.SMOKE_TEST_UPLOADED_MODEL_CASE in trainings or selection.serving:
            uploaded = upload_tiny_model(state, f"{name}-uploaded")
            starting_models[config.SMOKE_TEST_UPLOADED_MODEL_CASE] = {"from": uploaded}

        # 5. Each case's Pipeline Request, resolved the way users' are and stored for in-use checks.
        requests, gpu = {}, find_gpu(state.cluster)
        for case, training in trainings.items():
            data = finetune_case_request(case, name, starting_models[case], *training)
            requests[case], errors = validate_pipeline_request(
                data,
                {},
                state.hugging_face,
                engine,
                state.model_registry,
                state.object_store,
                state.settings,
                gpu,
            )
            if errors:
                raise RuntimeError(f"case {case} is invalid: {errors}")
        # An Adapter to quantize or evaluate is registered by its finetune case only once the run
        # started, so those requests skip validation.
        for case, made_by in quantizations.items():
            model = model_reference(f"{name}-{made_by}", 1) if made_by else base_model
            data = quantize_case_request(case, name, model)
            if made_by:
                requests[case] = PipelineRequest.model_validate(
                    {**data, "gpu_share": config.GPU_SHARE}
                )
                continue
            requests[case], errors = validate_pipeline_request(
                data,
                {},
                state.hugging_face,
                engine,
                state.model_registry,
                state.object_store,
                state.settings,
                gpu,
            )
            if errors:
                raise RuntimeError(f"case {case} is invalid: {errors}")
        for case in speculations:
            data = speculate_case_request(case, name, base_model)
            requests[case], errors = validate_pipeline_request(
                data,
                {},
                state.hugging_face,
                engine,
                state.model_registry,
                state.object_store,
                state.settings,
                gpu,
            )
            if errors:
                raise RuntimeError(f"case {case} is invalid: {errors}")
        for case, made_by in evaluations.items():
            model = model_reference(f"{name}-{made_by}", 1) if made_by else base_model
            data = evaluate_case_request(case, name, model)
            requests[case] = PipelineRequest.model_validate(data)
        requests = {case: requests[case] for case in cases if case in requests}
        resolved = {case: request.model_dump(mode="json") for case, request in requests.items()}

        # 6. The serving cases, which the reconciler runs once their model exists.
        serving = serving_cases(
            selection, trainings, quantizations, speculations, name, base_model, uploaded
        )
        # The judge case switches judging back to these settings once it's done.
        if config.SMOKE_TEST_JUDGE_CASE in serving:
            restore = judge_settings(engine).model_dump(mode="json")
            serving[config.SMOKE_TEST_JUDGE_CASE]["restore"] = restore
        # And the serve-router case the Router to these.
        if config.SMOKE_TEST_ROUTER_CASE in serving:
            restore = router_settings(engine).model_dump(mode="json")
            serving[config.SMOKE_TEST_ROUTER_CASE]["restore"] = restore
        set_pipeline(
            engine,
            pipeline_id,
            request={"fetch": base_model, **resolved, **serving},
            cases={**cases, **dict.fromkeys(serving, "pending")},
        )

        # 7. The run, one node per case; distill and sweep steps call the API with a step token.
        step_cases = {config.SMOKE_TEST_DISTILL_CASE, config.SMOKE_TEST_SWEEP_CASE}
        if step_cases & set(requests):
            token = issue_step_token(state.jwt_secret, pipeline_id)
            state.cluster.create_secret(pipeline_secret_name(pipeline_id), {"step_token": token})
        spec = compile_smoke_test(
            pipeline_id,
            name,
            fetched,
            selection.sandbox,
            requests,
            {
                case: made_by
                for case, made_by in {**quantizations, **evaluations}.items()
                if made_by
            },
            state.cluster.steps,
            state.settings,
        )
        run_id = state.cluster.submit_run(name, spec)
    except Exception as error:
        failure = f"Smoke Test {name} did not start: {error}"
        set_pipeline(engine, pipeline_id, status="failed", failure=failure)
        raise RuntimeError(failure) from None
    set_pipeline(engine, pipeline_id, kubeflow_run_id=run_id)
    return {"id": pipeline_id, "name": name, "kubeflow_run_url": kubeflow_run_url(run_id)}


def upload_tiny_model(state, name: str) -> str:
    """The `model:` Reference of the Smoke Test's tiny model, downloaded and then uploaded."""
    repo, commit = split_base_model_reference(
        pin_base_model(state.hugging_face, config.SMOKE_TEST_UPLOADED_MODEL, None)
    )
    with tempfile.TemporaryDirectory() as directory:
        state.hugging_face.download_model(repo, commit, Path(directory))
        uploaded = upload_model_directory(
            state.object_store, state.model_registry, name, Path(directory)
        )
    return model_reference(uploaded["name"], uploaded["version"])


def clean_up_smoke_tests(state) -> None:
    """Stops and deletes what every finished Smoke Test created, except its Kubeflow run."""
    engine, object_store, model_registry = state.engine, state.object_store, state.model_registry
    with engine.connect() as connection:
        rows = connection.execute(
            select(pipeline).where(is_smoke_test, ~unfinished, ~pipeline.c.cleaned_up)
        ).all()
    for row in rows:
        prefix = f"{row.name}-"
        # 1. Its Endpoints, which would keep their models in use, with their Stats History.
        for found in list_endpoints(engine, state.cluster.endpoint_environment.domain):
            if not found["name"].startswith(prefix):
                continue
            if found["status"] != "stopped":
                stop_endpoint(engine, state.cluster, found["name"])
            delete_endpoint(state, found["name"])

        # 2. Its test Harnesses, which only its Endpoints used.
        for found in list_harnesses(engine):
            if found["name"].startswith(prefix):
                delete_harness(state, found["name"])

        # 3. Judging and the Router as they were, if its cases never got to switch them back.
        if config.SMOKE_TEST_JUDGE_CASE in row.request:
            restore_judging(state, row.request[config.SMOKE_TEST_JUDGE_CASE])
        if config.SMOKE_TEST_ROUTER_CASE in row.request:
            restore_router(state, row.request[config.SMOKE_TEST_ROUTER_CASE])

        # 4. Its Datasets.
        for dataset in list_datasets(engine):
            if dataset["name"].startswith(prefix):
                for found in dataset["versions"]:
                    delete_dataset_version(engine, object_store, dataset["name"], found["version"])

        # 5. Its Model Versions with their files, then their Registered Models.
        names = set()
        for found in model_registry.model_versions():
            if found.name.startswith(prefix):
                delete_model_version(
                    engine, model_registry, object_store, found.name, found.version
                )
                names.add(found.name)
        for name in sorted(names):
            model_registry.delete_registered_model(name)

        # 6. The Checkpoints its failed or interrupted Phases kept.
        object_store.delete_all(object_store.bucket, f"{config.CHECKPOINTS_PREFIX}{row.id}/")

        # 7. Marked, as set_pipeline only changes unfinished Pipelines.
        with engine.begin() as connection:
            connection.execute(
                update(pipeline).where(pipeline.c.id == row.id).values(cleaned_up=True)
            )
