import {
  CircleAlert,
  LoaderCircle,
  Plus,
  Send,
  ThumbsDown,
  ThumbsUp,
  TriangleAlert,
} from "lucide-react";
import { useState } from "react";
import { pathOnThisOrigin } from "../address";
import { errorMessage, useApi } from "../api";
import { ENDPOINTS, ROUTER } from "../apiPaths";
import {
  AUTO_MODEL,
  CHAT_DEFAULTS,
  CHAT_SOURCE,
  ENDPOINT_LIST_REFRESH_MS,
  HARNESS_WARNING_HEADER,
  ROUTER_DECISION_HEADER,
  SOURCE_HEADER,
  TRACE_ID_HEADER,
} from "../config";
import type { Endpoint } from "../serving/endpoint";
import type { Router } from "../serving/RouterSettings";

type Rating = "up" | "down";
// A tool call, its result, or a Subagent starting or ending, as the Endpoint Proxy streams it.
type Step = { type: string; name?: string; role?: string; arguments?: string; content?: string };
type Turn = {
  role: "user" | "assistant";
  content: string;
  reasoning?: string;
  steps?: Step[];
  // Why a Harness was skipped, and why the answer was blocked or stopped.
  warnings?: string[];
  error?: string;
  // The answer's Request Trace, which Feedback refers to, and the Endpoint the Router chose.
  traceId?: string;
  answeredBy?: string;
  rating?: Rating;
};
type Settings = { system: string; temperature: string; max_tokens: string };
// Where a chat goes: an Endpoint's URL and key under its name, or the Router's with `auto`.
type Target = { url: string; key: string; model: string };
// The picker's value for the Router, which no Endpoint name can be.
const ROUTER_CHOICE = "Router";

/** A basic chat with a running Endpoint, through its URL and key, so it is traced like any
 * client's; the history lives in this page only. */
export default function ChatPage() {
  const endpoints = useApi<Endpoint[]>(ENDPOINTS, ENDPOINT_LIST_REFRESH_MS).data;
  const router = useApi<Router>(ROUTER, ENDPOINT_LIST_REFRESH_MS).data;
  const running = (endpoints ?? []).filter(
    (found) => found.status === "running" && !found.judge && !found.decision_model,
  );
  const [name, setName] = useState("");
  const [settings, setSettings] = useState<Settings>(CHAT_DEFAULTS);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();
  const endpoint = running.find((found) => found.name === name);
  const target: Target | undefined =
    name === ROUTER_CHOICE && router?.enabled
      ? { url: router.url, key: router.key, model: AUTO_MODEL }
      : endpoint && { url: endpoint.url, key: endpoint.key, model: endpoint.name };

  async function send() {
    if (!target || !draft.trim()) return;
    const history: Turn[] = [...turns, { role: "user", content: draft }];
    setTurns([...history, { role: "assistant", content: "" }]);
    setDraft("");
    setBusy(true);
    setError(undefined);
    try {
      await streamAnswer(target, settings, history, (answer) => setTurns([...history, answer]));
    } catch (failure) {
      // Undone, so sending again repeats it instead of sending an empty answer as history.
      setTurns(turns);
      setDraft(draft);
      setError(errorMessage(failure));
    }
    setBusy(false);
  }

  async function rate(index: number, rating: Rating) {
    const turn = turns[index];
    // A routed answer's Feedback goes to the Endpoint that answered it.
    const rated = turn.answeredBy
      ? running.find((found) => found.name === turn.answeredBy)
      : endpoint;
    if (!rated || !turn.traceId) return;
    setError(undefined);
    try {
      const response = await fetch(`${pathOnThisOrigin(rated.url)}/feedback`, {
        method: "POST",
        headers: { authorization: `Bearer ${rated.key}`, "content-type": "application/json" },
        body: JSON.stringify({ trace_id: turn.traceId, rating }),
      });
      if (!response.ok) throw new Error(`The Feedback was refused (${response.status})`);
      setTurns(turns.map((found, at) => (at === index ? { ...found, rating } : found)));
    } catch (failure) {
      setError(errorMessage(failure));
    }
  }

  return (
    <>
      <header className="page-header">
        <div>
          <h1>Chat</h1>
          <p className="muted">
            Try a running Endpoint, or the Router, which picks one; the chat goes through its URL,
            so it is traced and judged like any request, and is gone once you leave.
          </p>
        </div>
      </header>

      <div className="chat-controls">
        <label className="request-filter">
          <span>Endpoint</span>
          <select
            value={name}
            onChange={(event) => {
              setName(event.target.value);
              setTurns([]);
            }}
          >
            <option value="">Pick a running Endpoint</option>
            {router?.enabled && <option value={ROUTER_CHOICE}>Router</option>}
            {running.map((found) => (
              <option key={found.name}>{found.name}</option>
            ))}
          </select>
        </label>
        <button type="button" className="button ghost small" onClick={() => setTurns([])}>
          <Plus size={14} /> New chat
        </button>
      </div>
      <details className="judge-advanced">
        <summary>Settings</summary>
        <div className="chat-settings">
          <label className="request-filter">
            <span>System prompt</span>
            <textarea
              rows={2}
              value={settings.system}
              onChange={(event) => setSettings({ ...settings, system: event.target.value })}
            />
          </label>
          <label className="request-filter">
            <span>Temperature</span>
            <input
              type="number"
              step="0.1"
              min={0}
              value={settings.temperature}
              onChange={(event) => setSettings({ ...settings, temperature: event.target.value })}
            />
          </label>
          <label className="request-filter">
            <span>Max tokens</span>
            <input
              type="number"
              min={1}
              value={settings.max_tokens}
              onChange={(event) => setSettings({ ...settings, max_tokens: event.target.value })}
            />
          </label>
        </div>
      </details>

      <section className="chat-turns" aria-label="Chat">
        {turns.map((turn, index) => (
          // Turns have no IDs, and their order never changes.
          // biome-ignore lint/suspicious/noArrayIndexKey: see above.
          <div key={index} className={`chat-message ${turn.role}`}>
            <span className="muted">
              {turn.role}
              {turn.answeredBy && ` · answered by ${turn.answeredBy}`}
            </span>
            {!!turn.warnings?.length && (
              <p className="banner warning">
                <TriangleAlert size={16} /> {turn.warnings.join("; ")}
              </p>
            )}
            {turn.reasoning && (
              <details className="reasoning">
                <summary>Reasoning</summary>
                <pre>{turn.reasoning}</pre>
              </details>
            )}
            {!!turn.steps?.length && (
              <details className="reasoning">
                <summary>
                  {turn.steps.length} step{turn.steps.length === 1 ? "" : "s"}
                </summary>
                {turn.steps.map((step, at) => (
                  // biome-ignore lint/suspicious/noArrayIndexKey: the steps of one answer, in order.
                  <pre key={at} className="chat-step">
                    {stepText(step)}
                  </pre>
                ))}
              </details>
            )}
            <ChatText text={turn.content} />
            {turn.error && (
              <p className="banner danger">
                <CircleAlert size={16} /> {turn.error}
              </p>
            )}
            {turn.traceId && (
              <span className="chat-rating">
                {(["up", "down"] as const).map((rating) => {
                  const Thumb = rating === "up" ? ThumbsUp : ThumbsDown;
                  const label = rating === "up" ? "Good answer" : "Bad answer";
                  const chosen = turn.rating === rating;
                  return (
                    <button
                      key={rating}
                      type="button"
                      className={`icon-button ${chosen ? "chosen" : ""}`}
                      aria-label={label}
                      aria-pressed={chosen}
                      title={label}
                      // A rating sent while the next answer streams would be lost to its updates.
                      disabled={busy}
                      onClick={() => rate(index, rating)}
                    >
                      <Thumb size={14} fill={chosen ? "currentColor" : "none"} />
                    </button>
                  );
                })}
              </span>
            )}
          </div>
        ))}
      </section>
      {error && (
        <p className="banner danger">
          <CircleAlert size={16} /> {error}
        </p>
      )}
      <form
        className="chat-input"
        onSubmit={(event) => {
          event.preventDefault();
          send();
        }}
      >
        <textarea
          aria-label="Message"
          rows={3}
          value={draft}
          disabled={!target}
          onChange={(event) => setDraft(event.target.value)}
        />
        <button type="submit" className="button primary" disabled={!target || busy}>
          {busy ? <LoaderCircle className="spin" size={16} /> : <Send size={16} />} Send
        </button>
      </form>
    </>
  );
}

/** Streams the Endpoint's or Router's answer to the history, handing each update of it to
 * `onAnswer`. */
async function streamAnswer(
  target: Target,
  settings: Settings,
  history: Turn[],
  onAnswer: (answer: Turn) => void,
) {
  // 1. The request, with the settings that are set.
  const system = settings.system.trim() ? [{ role: "system", content: settings.system }] : [];
  const response = await fetch(`${pathOnThisOrigin(target.url)}/chat/completions`, {
    method: "POST",
    headers: {
      authorization: `Bearer ${target.key}`,
      "content-type": "application/json",
      [SOURCE_HEADER]: CHAT_SOURCE,
    },
    body: JSON.stringify({
      model: target.model,
      stream: true,
      messages: [...system, ...history.map(({ role, content }) => ({ role, content }))],
      ...(settings.temperature && { temperature: Number(settings.temperature) }),
      ...(settings.max_tokens && { max_tokens: Number(settings.max_tokens) }),
    }),
  });
  // 2. A Harness's refusal is the answer's error; a skipped Harness is a warning.
  const answer: Turn = { role: "assistant", content: "", reasoning: "", steps: [] };
  answer.traceId = response.headers.get(TRACE_ID_HEADER) ?? undefined;
  const decision = response.headers.get(ROUTER_DECISION_HEADER);
  if (decision) answer.answeredBy = JSON.parse(decision).chosen;
  const warning = response.headers.get(HARNESS_WARNING_HEADER);
  answer.warnings = warning ? warning.split(" | ") : [];
  if (!response.ok || !response.body) {
    const text = await response.text();
    const refused = harnessError(text);
    if (!refused) throw new Error(`The Endpoint answered ${response.status}: ${text}`);
    onAnswer({ ...answer, error: refused });
    return;
  }

  // 3. Its server-sent events, each adding to the answer, its reasoning or its steps.
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let pending = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    pending += value;
    const lines = pending.split("\n");
    pending = lines.pop() ?? "";
    for (const line of lines) {
      const data = line.startsWith("data:") ? line.slice("data:".length).trim() : "";
      if (!data || data === "[DONE]") continue;
      const event = JSON.parse(data);
      if (event.mlp_step) answer.steps = [...(answer.steps ?? []), event.mlp_step];
      if (event.mlp_warning) answer.warnings = [...(answer.warnings ?? []), event.mlp_warning];
      if (event.error) answer.error = harnessError(data) ?? JSON.stringify(event.error);
      const delta = event.choices?.[0]?.delta ?? {};
      answer.content += delta.content ?? "";
      // vLLM names it `reasoning_content`, newer ones `reasoning`.
      answer.reasoning += delta.reasoning_content ?? delta.reasoning ?? "";
    }
    onAnswer({ ...answer });
  }
}

/** What a Harness refused with: a Block's reason or the limit hit; else nothing. */
function harnessError(text: string): string | undefined {
  try {
    const { error } = JSON.parse(text);
    if (error?.type === "harness_limit") {
      return `The request hit its ${error.limit} limit (${error.used} of ${error.max})`;
    }
    return error?.message;
  } catch {
    return undefined;
  }
}

function stepText(step: Step): string {
  if (step.type === "tool_call") return `→ ${step.name}(${step.arguments ?? ""})`;
  if (step.type === "tool_result") return `← ${step.name}: ${step.content ?? ""}`;
  if (step.type === "subagent_start") return `Subagent (${step.role}) started`;
  if (step.type === "subagent_end") return `Subagent (${step.role}) answered`;
  return JSON.stringify(step);
}

// Plain text, with ``` fences shown as code blocks.
function ChatText({ text }: { text: string }) {
  return (
    <>
      {text.split("```").map((part, index) =>
        index % 2 ? (
          // biome-ignore lint/suspicious/noArrayIndexKey: the parts of one text, in order.
          <pre key={index} className="chat-code">
            <code>{part.replace(/^\w*\n/, "")}</code>
          </pre>
        ) : (
          // biome-ignore lint/suspicious/noArrayIndexKey: the parts of one text, in order.
          <pre key={index}>{part}</pre>
        ),
      )}
    </>
  );
}
