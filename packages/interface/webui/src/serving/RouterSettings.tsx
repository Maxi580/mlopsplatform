import { LoaderCircle, RefreshCw, Save } from "lucide-react";
import { useEffect, useState } from "react";
import { urlOnThisOrigin } from "../address";
import { callApi, errorMessage, useApi } from "../api";
import { REFRESH_ROUTER_KEY, ROUTER } from "../apiPaths";
import { ENDPOINT_LIST_REFRESH_MS } from "../config";
import { NO_CATALOG } from "../fields/catalog";
import ModelPicker from "../fields/ModelPicker";
import CopyValue from "./CopyValue";
import type { Endpoint } from "./endpoint";

type DecisionModel = {
  endpoint: string | null;
  host: string | null;
  gpu_memory_utilization: number | null;
};
// What `GET /router` answers: the settings, its URL and key, and the hosted Decision Model's
// status and pinned model while there is one.
export type Router = {
  enabled: boolean;
  decision_model: DecisionModel;
  prompt: string;
  fixed_prompt: string;
  url: string;
  key: string;
  status: string | null;
  model: string | null;
};
type Draft = {
  uses: "endpoint" | "host";
  endpoint: string;
  host: string;
  gpuShare: string;
  prompt: string;
};

/** The Router on or off, its Decision Model (a running Endpoint, or one it hosts), its prompt, and
 * its URL and Router Key. */
export default function RouterSettings({
  endpoints,
  onSaved,
}: {
  endpoints: Endpoint[];
  onSaved: (text: string, failed: boolean) => void;
}) {
  // Reloaded, as the button shows what's stored, which a Smoke Test or a failed save can change.
  const stored = useApi<Router>(ROUTER, ENDPOINT_LIST_REFRESH_MS);
  const router = stored.data;
  const [draft, setDraft] = useState<Draft>();
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    if (router && !draft) setDraft(draftOf(router));
  }, [router, draft]);
  const running = endpoints.filter(
    (found) => found.status === "running" && !found.judge && !found.decision_model,
  );

  if (!router || !draft) return <LoaderCircle className="spin" size={16} />;

  async function save(enabled: boolean) {
    if (!draft) return;
    setBusy(true);
    const decision_model =
      draft.uses === "endpoint"
        ? { endpoint: draft.endpoint }
        : {
            host: draft.host.trim(),
            ...(draft.gpuShare.trim() && { gpu_memory_utilization: Number(draft.gpuShare) }),
          };
    try {
      await callApi(ROUTER, { enabled, decision_model, prompt: draft.prompt }, "PUT");
      onSaved(enabled ? "The Router is on" : "The Router is off", false);
    } catch (failure) {
      onSaved(errorMessage(failure), true);
    }
    await stored.reload();
    setBusy(false);
  }

  async function refreshKey() {
    try {
      await callApi(REFRESH_ROUTER_KEY, {});
      onSaved("New Router Key; the old one no longer works", false);
    } catch (failure) {
      onSaved(errorMessage(failure), true);
    }
    await stored.reload();
  }

  return (
    <form
      className="card serve-form"
      onSubmit={(event) => {
        event.preventDefault();
        save(router.enabled);
      }}
    >
      <button
        type="button"
        className={`button judge-switch ${router.enabled ? "success" : "danger"}`}
        disabled={busy}
        onClick={() => save(!router.enabled)}
      >
        {router.enabled ? "Router is activated" : "Router is deactivated"}
      </button>
      <div className="field-grid">
        <div className="field">
          <span className="field-label">URL</span>
          <CopyValue label="Router URL" value={urlOnThisOrigin(router.url)} />
        </div>
        <div className="field">
          <span className="field-label">Router Key</span>
          <span className="copy-value">
            <CopyValue label="Router Key" value={router.key} hidden />
            <button
              type="button"
              className="icon-button"
              aria-label="Refresh Router Key"
              title="Refresh Router Key; the old one stops working"
              onClick={refreshKey}
            >
              <RefreshCw size={14} />
            </button>
          </span>
        </div>
      </div>
      <fieldset className="router-decision-model">
        <legend className="field-label">Decision Model</legend>
        <label>
          <input
            type="radio"
            name="decision-model"
            checked={draft.uses === "endpoint"}
            onChange={() => setDraft({ ...draft, uses: "endpoint" })}
          />{" "}
          Use a running Endpoint (no extra GPU; it stays a candidate)
        </label>
        <label>
          <input
            type="radio"
            name="decision-model"
            checked={draft.uses === "host"}
            onChange={() => setDraft({ ...draft, uses: "host" })}
          />{" "}
          Host one
          {router.model && ` (${router.model}, ${router.status})`}
        </label>
        {draft.uses === "endpoint" ? (
          <select
            aria-label="Decision Model Endpoint"
            value={draft.endpoint}
            onChange={(event) => setDraft({ ...draft, endpoint: event.target.value })}
          >
            <option value="">Pick a running Endpoint</option>
            {running.map((found) => (
              <option key={found.name}>{found.name}</option>
            ))}
          </select>
        ) : (
          <div className="field-grid">
            <div className="field">
              <label className="field-label" htmlFor="decision-model-host">
                Base Model <code>host</code>
              </label>
              <ModelPicker
                id="decision-model-host"
                label="Base Model"
                value={draft.host}
                references={["hf:"]}
                catalog={NO_CATALOG}
                onChange={(host) => setDraft({ ...draft, host })}
              />
            </div>
            <div className="field">
              <label className="field-label" htmlFor="decision-model-gpu-share">
                GPU Share <code>gpu_memory_utilization</code>
              </label>
              <input
                id="decision-model-gpu-share"
                type="number"
                step="0.01"
                min={0}
                max={1}
                placeholder="calculated"
                value={draft.gpuShare}
                onChange={(event) => setDraft({ ...draft, gpuShare: event.target.value })}
              />
            </div>
          </div>
        )}
      </fieldset>
      <div className="field judge-system-prompt">
        <span className="field-label">Fixed prompt</span>
        <p className="muted">{router.fixed_prompt}</p>
        <label className="field-label" htmlFor="router-prompt">
          Your prompt <code>prompt</code>
        </label>
        <textarea
          id="router-prompt"
          rows={3}
          value={draft.prompt}
          onChange={(event) => setDraft({ ...draft, prompt: event.target.value })}
        />
      </div>
      <div className="serve-actions">
        <button type="submit" className="button primary" disabled={busy}>
          {busy ? <LoaderCircle className="spin" size={16} /> : <Save size={16} />}
          Save
        </button>
      </div>
    </form>
  );
}

function draftOf(router: Router): Draft {
  const { endpoint, host, gpu_memory_utilization } = router.decision_model;
  return {
    uses: endpoint ? "endpoint" : "host",
    endpoint: endpoint ?? "",
    host: host ?? "",
    gpuShare: gpu_memory_utilization == null ? "" : String(gpu_memory_utilization),
    prompt: router.prompt,
  };
}
