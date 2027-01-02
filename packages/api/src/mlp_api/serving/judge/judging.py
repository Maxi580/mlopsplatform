import json
import logging
import threading
from datetime import UTC, datetime

from pydantic import BaseModel, Field
from sqlalchemy import Engine, select, update

from mlp_api.serving.endpoints.lifecycle import find_endpoint, traces_experiment_id
from mlp_api.serving.endpoints.request_traces import request_content
from mlp_api.serving.endpoints.stats_history import day_run_id, round_ms
from mlp_api.serving.judge.settings import judge_settings
from mlp_core import config
from mlp_core.tables import endpoint

logger = logging.getLogger(__name__)


class Judging(BaseModel):
    """An Endpoint's opt-in: whether the Judge scores every Nth answer, at most so many an hour."""

    judged: bool
    every: int = Field(config.JUDGE_EVERY, ge=1)
    max_per_hour: int = Field(config.JUDGE_MAX_PER_HOUR, ge=1)


# Switched on, it counts traces from now on.
def set_endpoint_judging(engine: Engine, name: str, judging: Judging, now: datetime) -> None:
    """Opts the Endpoint in or out of judging; LookupError if there is none with the name."""
    found = find_endpoint(engine, name)
    if found is None:
        raise LookupError(f"No Endpoint {name}")
    values = {
        "judged": judging.judged,
        "judge_every": judging.every,
        "judge_max_per_hour": judging.max_per_hour,
    }
    if judging.judged and not found.judged:
        values |= {"judging_since": now, "judge_count": 0}
    with engine.begin() as connection:
        connection.execute(update(endpoint).where(endpoint.c.id == found.id).values(**values))


def judge_forever(state, stop: threading.Event) -> None:
    """Judges every JUDGING_INTERVAL until `stop` is set; a failed round is retried."""
    while not stop.wait(config.JUDGING_INTERVAL.total_seconds()):
        try:
            judge_once(state, datetime.now(UTC))
        except Exception:
            logger.exception("Judging failed")


def judge_once(state, now: datetime) -> None:
    """Scores each judged Endpoint's next selected Request Traces, while the Judge runs."""
    judge = find_endpoint(state.engine, config.JUDGE_ENDPOINT_NAME)
    if judge is None or judge.status != "running":
        return
    system_prompt = judge_settings(state.engine).system_prompt
    with state.engine.connect() as connection:
        rows = connection.execute(select(endpoint).where(endpoint.c.judged)).all()
    for row in rows:
        try:
            judge_endpoint(state, row, system_prompt, now)
        except Exception:
            logger.exception("Judging Endpoint %s's answers failed", row.name)


def judge_endpoint(state, row, system_prompt: str, now: datetime) -> None:
    """Scores every Nth of the Endpoint's new traces, oldest first, up to the hour's cap."""
    # The rest are tagged, so none is looked at twice.
    # 1. The traces not looked at yet, whose answer the Endpoint Proxy recorded.
    registry = state.model_registry
    # SQLite, which tests use, keeps no time zone.
    since = row.judging_since.replace(tzinfo=row.judging_since.tzinfo or UTC)
    clauses = [
        ("trace.timestamp_ms", ">=", round_ms(since)),
        ("tag.status", "IS NOT NULL", None),
        (f"tag.{config.JUDGE_SCORE_TAG}", "IS NULL", None),
        (f"tag.{config.JUDGE_STATUS_TAG}", "IS NULL", None),
    ]
    experiment_id = traces_experiment_id(state, row.name)
    infos, _ = registry.search_traces(
        experiment_id, clauses, config.JUDGING_ORDER, config.JUDGING_BATCH
    )

    # 2. Every Nth by arrival scored, a failed answer skipped, the rest passed over.
    count = row.judge_count
    for info in infos:
        selected = (count + 1) % row.judge_every == 0
        if selected and judged_this_hour(state, row.name, now) >= row.judge_max_per_hour:
            break
        count += 1
        if not selected:
            registry.set_trace_tag(info["trace_id"], config.JUDGE_STATUS_TAG, "unselected")
        elif info.get("tags", {}).get("status") == "error":
            registry.set_trace_tag(info["trace_id"], config.JUDGE_STATUS_TAG, "skipped")
        else:
            judge_trace(state, row.name, info, system_prompt)
            hour, judged = state.judgments[row.name]
            state.judgments[row.name] = (hour, judged + 1)

    # 3. The count kept, so a restart selects the same traces.
    with state.engine.begin() as connection:
        query = update(endpoint).where(endpoint.c.id == row.id).values(judge_count=count)
        connection.execute(query)


# Counted in memory per hour; after a restart the cap starts over, which is fine for a cap.
def judged_this_hour(state, name: str, now: datetime) -> int:
    hour = now.strftime("%Y-%m-%d %H")
    found, judged = state.judgments.get(name, (hour, 0))
    if found != hour:
        judged = 0
    state.judgments[name] = (hour, judged)
    return judged


def judge_trace(state, name: str, info: dict, system_prompt: str) -> None:
    """Stores the Judge's score of the trace's answer; a failed one marks it, never retried."""
    # 1. The Judge's answer to its system prompt and the trace's content.
    registry = state.model_registry
    [trace] = registry.batch_get_traces([info["trace_id"]])
    request = {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": judge_user_message(request_content(trace))},
        ],
        "response_format": config.JUDGE_RESPONSE_FORMAT,
        **config.JUDGE_SAMPLING,
    }
    try:
        answer = state.model_servers.ask_endpoint(
            config.JUDGE_ENDPOINT_NAME, request, config.JUDGING_TIMEOUT.total_seconds()
        )
        judgment = json.loads(answer["choices"][0]["message"]["content"])
        score, reason = int(judgment["score"]), str(judgment["reason"])
        if not config.JUDGE_SCORES[0] <= score <= config.JUDGE_SCORES[1]:
            raise ValueError(f"score {score} is out of range")
    except Exception:
        logger.warning("The Judge's score of trace %s failed", info["trace_id"], exc_info=True)
        registry.set_trace_tag(info["trace_id"], config.JUDGE_STATUS_TAG, "failed")
        return

    # 2. The Judge Score on the trace, and in the Stats History at the trace's time.
    registry.set_feedback(info, config.JUDGE_ASSESSMENT, score, "LLM_JUDGE", reason)
    registry.set_trace_tag(info["trace_id"], config.JUDGE_SCORE_TAG, str(score))
    arrived = datetime.fromisoformat(info["request_time"])
    run_id = day_run_id(state, name, arrived)
    metric = {config.JUDGE_SCORE_METRIC: score}
    registry.log_metrics(run_id, metric, int(arrived.timestamp()), round_ms(arrived))


def judge_user_message(content: dict) -> str:
    conversation = "\n\n".join(
        f"{message.get('role')}: {text_of(message.get('content'))}"
        for message in content["messages"]
    )
    if content["tools"]:
        conversation += f"\n\nTools offered: {json.dumps(content['tools'])}"
    answer = content["answer"] or ""
    if content["tool_calls"]:
        answer += f"\n\nTool calls: {json.dumps(content['tool_calls'])}"
    return config.JUDGE_USER_MESSAGE.format(
        conversation=conversation,
        reasoning=content["reasoning"] or "(none)",
        answer=answer or "(empty)",
    )


def text_of(content) -> str:
    return content if isinstance(content, str) else json.dumps(content)
