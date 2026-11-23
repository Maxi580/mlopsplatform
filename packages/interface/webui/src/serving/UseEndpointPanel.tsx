import { CircleAlert, LoaderCircle, Save } from "lucide-react";
import { useState } from "react";
import { urlOnThisOrigin } from "../address";
import { callApi, errorMessage, useApi } from "../api";
import { endpointHarnesses, HARNESSES } from "../apiPaths";
import { HARNESS_LIMIT_DEFAULTS } from "../config";
import HarnessSection from "../harnesses/HarnessSection";
import { type Harness, toolsOf } from "../harnesses/harness";
import type { Endpoint, HarnessOptions } from "./endpoint";

/** The tools the Endpoint's Harnesses offer, and how to call it with the OpenAI SDK or curl. */
export function UseEndpointPanel({ endpoint }: { endpoint: Endpoint }) {
  const listed = useApi<Harness[]>(HARNESSES).data ?? [];
  const selected = endpoint.spec.harnesses ?? [];
  const tools = listed
    .filter((harness) => selected.includes(harness.name))
    .flatMap((harness) => toolsOf(harness).map((tool) => ({ ...tool, harness: harness.name })));
  const url = urlOnThisOrigin(endpoint.url);
  const examples = endpointExamples(url, endpoint.name);
  return (
    <section className="storage-section">
      <h2>Use this Endpoint</h2>
      <p className="muted">
        Any OpenAI client works with its URL and its Endpoint Key as the API key. The model calls
        the tools below itself; tools you send in <code>tools</code> come back to you as{" "}
        <code>tool_calls</code>, and you send their results in your next request.
      </p>
      {tools.length > 0 && (
        <ul className="tool-list">
          {tools.map((tool) => (
            <li key={tool.name}>
              <code>{tool.name}</code> <span className="muted">({tool.harness})</span>{" "}
              {tool.description}
            </li>
          ))}
        </ul>
      )}
      <div className="example-grid">
        {Object.entries(examples).map(([title, code]) => (
          <div key={title} className="card">
            <h3>{title}</h3>
            <pre className="code-view">{code}</pre>
          </div>
        ))}
      </div>
    </section>
  );
}

function endpointExamples(url: string, model: string): Record<string, string> {
  const tool = `{"type": "function", "function": {"name": "get_time", "description": "The current time.", "parameters": {"type": "object", "properties": {}}}}`;
  return {
    "OpenAI SDK": `from openai import OpenAI

client = OpenAI(base_url="${url}", api_key=ENDPOINT_KEY)
answer = client.chat.completions.create(
    model="${model}",
    messages=[{"role": "user", "content": "Say hi."}],
)
print(answer.choices[0].message.content)`,
    "OpenAI SDK with a client tool": `tools = [${tool}]
answer = client.chat.completions.create(model="${model}", messages=messages, tools=tools)
message = answer.choices[0].message
if message.tool_calls:  # Your tool: run it and send its result back.
    call = message.tool_calls[0]
    messages += [message, {"role": "tool", "tool_call_id": call.id, "content": "12:00"}]
    answer = client.chat.completions.create(model="${model}", messages=messages, tools=tools)`,
    curl: `curl ${url}/chat/completions \\
  -H "Authorization: Bearer $ENDPOINT_KEY" -H "Content-Type: application/json" \\
  -d '{"model": "${model}", "messages": [{"role": "user", "content": "Say hi."}]}'`,
    "curl with a client tool": `curl ${url}/chat/completions \\
  -H "Authorization: Bearer $ENDPOINT_KEY" -H "Content-Type: application/json" \\
  -d '{"model": "${model}", "messages": [{"role": "user", "content": "What time is it?"}],
       "tools": [${tool}]}'`,
  };
}

/** The Endpoint's Harness section; a save applies from its next request. */
export function EndpointHarnessesForm({
  endpoint,
  onSaved,
}: {
  endpoint: Endpoint;
  onSaved: () => void;
}) {
  const { spec } = endpoint;
  const [options, setOptions] = useState<HarnessOptions>({
    system_prompt: spec.system_prompt ?? "",
    harnesses: spec.harnesses ?? [],
    harness_limits: { ...HARNESS_LIMIT_DEFAULTS, ...spec.harness_limits },
  });
  const [error, setError] = useState<string>();
  const [saved, setSaved] = useState(false);
  const [busy, setBusy] = useState(false);

  async function save() {
    setBusy(true);
    setError(undefined);
    try {
      await callApi(endpointHarnesses(endpoint.name), options, "PUT");
      setSaved(true);
      onSaved();
    } catch (failure) {
      setError(errorMessage(failure));
    }
    setBusy(false);
  }

  return (
    <form
      className="card serve-form"
      onSubmit={(event) => {
        event.preventDefault();
        save();
      }}
    >
      <HarnessSection
        value={options}
        onChange={(changed) => {
          setOptions(changed);
          setSaved(false);
        }}
        error={error}
      />
      <div className="serve-actions">
        {saved && <span className="muted">Saved; it applies from the next request.</span>}
        {error && <CircleAlert size={16} className="danger" />}
        <button type="submit" className="button primary small" disabled={busy}>
          {busy ? <LoaderCircle className="spin" size={14} /> : <Save size={14} />} Save
        </button>
      </div>
    </form>
  );
}
