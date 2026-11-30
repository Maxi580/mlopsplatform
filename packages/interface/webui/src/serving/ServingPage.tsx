import {
  CircleAlert,
  Gavel,
  LoaderCircle,
  Play,
  RefreshCw,
  RotateCcw,
  Square,
  Tags,
  Trash2,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { urlOnThisOrigin } from "../address";
import { ApiError, callApi, errorMessage, useApi } from "../api";
import {
  ENDPOINTS,
  endpointByName,
  endpointLog,
  MODELS,
  refreshEndpointKey,
  restartEndpoint,
  SCHEMA,
  stopEndpoint,
} from "../apiPaths";
import { ENDPOINT_LIST_REFRESH_MS } from "../config";
import { NO_CATALOG } from "../fields/catalog";
import GpuShareField from "../fields/GpuShareField";
import ModelPicker from "../fields/ModelPicker";
import { formatShare } from "../fields/numbers";
import HarnessSection, { changedHarnessOptions, NO_HARNESSES } from "../harnesses/HarnessSection";
import FailureRow from "../pipelines/FailureRow";
import FormSectionView from "../pipelines/FormSectionView";
import {
  type FieldError,
  type FormSection,
  type FormValues,
  pipelineRequestFromForm,
  placeErrors,
} from "../pipelines/pipelineForm";
import StatusBadge from "../pipelines/StatusBadge";
import type { RegisteredModel } from "../storage/storage";
import CopyValue from "./CopyValue";
import EndpointPreview from "./EndpointPreview";
import {
  type Endpoint,
  formatSeconds,
  type HarnessOptions,
  type PublishedSchema,
  ratePerSecond,
  servingOptionsForm,
} from "./endpoint";
import JudgeSettings from "./JudgeSettings";
import JudgingForm from "./JudgingForm";
import ProfileForm from "./ProfileForm";
import RouterSettings from "./RouterSettings";
import SpeculatorPicker, { type Speculative } from "./SpeculatorPicker";

type Notice = { text: string; failed: boolean };

export default function ServingPage() {
  const endpoints = useApi<Endpoint[]>(ENDPOINTS, ENDPOINT_LIST_REFRESH_MS);
  const tokensPerSecond = useTokensPerSecond(endpoints.data);
  const judgeRunning = !!endpoints.data?.some((found) => found.judge && found.status === "running");
  const [notice, setNotice] = useState<Notice>();

  async function stop(name: string) {
    try {
      await callApi(stopEndpoint(name), {});
      setNotice({ text: `Stopped ${name}`, failed: false });
    } catch (failure) {
      setNotice({ text: errorMessage(failure), failed: true });
    }
    endpoints.reload();
  }

  async function restart(name: string, gpuShare: string) {
    try {
      const body = gpuShare ? { gpu_memory_utilization: Number(gpuShare) } : {};
      await callApi(restartEndpoint(name), body);
      setNotice({ text: `Restarted ${name}; it answers once vLLM is ready`, failed: false });
    } catch (failure) {
      setNotice({ text: errorMessage(failure), failed: true });
    }
    endpoints.reload();
  }

  async function refreshKey(name: string) {
    try {
      await callApi(refreshEndpointKey(name), {});
      setNotice({
        text: `New Endpoint Key for ${name}; the old one no longer works`,
        failed: false,
      });
    } catch (failure) {
      setNotice({ text: errorMessage(failure), failed: true });
    }
    endpoints.reload();
  }

  async function remove(name: string) {
    try {
      await callApi(endpointByName(name), undefined, "DELETE");
      setNotice({ text: `Deleted ${name}`, failed: false });
    } catch (failure) {
      setNotice({ text: errorMessage(failure), failed: true });
    }
    endpoints.reload();
  }

  return (
    <>
      <header className="page-header">
        <div>
          <h1>Serving</h1>
          <p className="muted">
            OpenAI-compatible Endpoints, each opened by its own Endpoint Key; they run until
            stopped.
          </p>
        </div>
      </header>

      {notice && (
        <p className={`banner ${notice.failed ? "danger" : "success"}`}>
          {notice.failed && <CircleAlert size={16} />} {notice.text}
        </p>
      )}
      {endpoints.error && (
        <p className="banner danger">
          <CircleAlert size={16} /> {endpoints.error.message}
        </p>
      )}

      {endpoints.data?.length === 0 && <p className="muted">No Endpoints yet; start one below.</p>}
      {!!endpoints.data?.length && (
        <div className="card table-card">
          <table className="endpoint-table">
            <thead>
              <tr>
                {[
                  "Endpoint",
                  "Model",
                  "Status",
                  "GPU Share",
                  "Load",
                  "Tokens/s",
                  "TTFT",
                  "URL",
                  "Key",
                  "Started (UTC)",
                ].map((column) => (
                  <th key={column}>{column}</th>
                ))}
                <th aria-label="Actions" />
              </tr>
            </thead>
            <tbody>
              {endpoints.data.map((endpoint) => (
                <EndpointRow
                  // Older databases may have several stopped Endpoints with one name.
                  key={`${endpoint.name}-${endpoint.created_at}`}
                  endpoint={endpoint}
                  tokensPerSecond={tokensPerSecond[endpoint.name]}
                  judgeRunning={judgeRunning}
                  onSaved={(text, failed) => {
                    setNotice({ text, failed });
                    return endpoints.reload();
                  }}
                  onStop={stop}
                  onRestart={restart}
                  onRefreshKey={refreshKey}
                  onDelete={remove}
                />
              ))}
            </tbody>
          </table>
        </div>
      )}

      <section className="storage-section">
        <h2>Judge</h2>
        <p className="muted">
          One vLLM server that scores the answers of the Endpoints that opt in; it runs while
          judging is enabled, on the platform's GPUs per Endpoint.
        </p>
        <JudgeSettings
          onSaved={(text, failed) => {
            setNotice({ text, failed });
            endpoints.reload();
          }}
        />
      </section>

      <section className="storage-section">
        <h2>Router</h2>
        <p className="muted">
          One URL that sends each chat to the running Endpoint that fits it best, as a Decision
          Model rates it by the Endpoints' Profiles; clients call it with model <code>auto</code>.
        </p>
        <RouterSettings
          endpoints={endpoints.data ?? []}
          onSaved={(text, failed) => {
            setNotice({ text, failed });
            endpoints.reload();
          }}
        />
      </section>

      <section className="storage-section">
        <h2>Start an Endpoint</h2>
        <p className="muted">
          Any Model Version or Base Model, optionally drafting with n-gram or a Speculator; GPUs
          come from the platform settings.
        </p>
        <StartForm
          onStarted={(name) => {
            setNotice({
              text: `Started ${name}; it answers once vLLM is ready`,
              failed: false,
            });
            endpoints.reload();
          }}
        />
      </section>
    </>
  );
}

/** Generated tokens per second of each Endpoint, between the list's last two readings. */
function useTokensPerSecond(endpoints?: Endpoint[]): Record<string, number | null> {
  type Readings = Record<string, { value: number; at: string }>;
  const [readings, setReadings] = useState<{ earlier: Readings; later: Readings }>({
    earlier: {},
    later: {},
  });
  useEffect(() => {
    if (!endpoints) return;
    const later = Object.fromEntries(
      endpoints.flatMap(({ name, stats }) =>
        stats ? [[name, { value: stats.generation_tokens, at: stats.read_at }]] : [],
      ),
    );
    setReadings((previous) => ({ earlier: previous.later, later }));
  }, [endpoints]);
  return Object.fromEntries(
    Object.entries(readings.later).map(([name, reading]) => [
      name,
      ratePerSecond(readings.earlier[name], reading),
    ]),
  );
}

function EndpointRow({
  endpoint,
  tokensPerSecond,
  judgeRunning,
  onSaved,
  onStop,
  onRestart,
  onRefreshKey,
  onDelete,
}: {
  endpoint: Endpoint;
  tokensPerSecond?: number | null;
  judgeRunning: boolean;
  onSaved: (text: string, failed: boolean) => Promise<void>;
  onStop: (name: string) => void;
  onRestart: (name: string, gpuShare: string) => void;
  onRefreshKey: (name: string) => void;
  onDelete: (name: string) => void;
}) {
  const [judgingOpen, setJudgingOpen] = useState(false);
  const [profileOpen, setProfileOpen] = useState(false);
  const [restarting, setRestarting] = useState(false);
  const stopped = endpoint.status === "stopped";
  // The API starts and stops the Judge and the hosted Decision Model, and only it calls them.
  const managed = endpoint.judge || endpoint.decision_model;
  const { stats } = endpoint;
  const started = endpoint.created_at.slice(0, 16).replace("T", " ");
  return (
    <>
      <tr className={judgingOpen || profileOpen ? "judging-open" : undefined}>
        <td className="pipeline-name" title={endpoint.name}>
          <span className="cut-off-name">
            {managed ? (
              <strong>{endpoint.judge ? "Judge" : "Decision Model"}</strong>
            ) : (
              <Link to={`/serving/${endpoint.name}`}>{endpoint.name}</Link>
            )}
          </span>
        </td>
        <td className="cut-off">
          <CopyValue label="model" value={endpoint.model} />
        </td>
        <td>
          <StatusBadge status={endpoint.status} />
          {endpoint.judging.judged && !judgeRunning && (
            <span className="badge status-stopped" title="Its answers wait until the Judge runs">
              Judge stopped
            </span>
          )}
        </td>
        <td>{formatShare(endpoint.gpu_share)}</td>
        <td title={stats ? `${stats.running} running · ${stats.waiting} waiting` : undefined}>
          {stats ? `${stats.running} · ${stats.waiting}` : "—"}
        </td>
        <td>{stats && tokensPerSecond != null ? tokensPerSecond.toFixed(1) : "—"}</td>
        <td>{stats ? formatSeconds(stats.time_to_first_token_p50) : "—"}</td>
        <td className="cut-off">
          {!stopped && !managed && <CopyValue label="URL" value={urlOnThisOrigin(endpoint.url)} />}
        </td>
        <td>
          {!stopped && !managed && (
            <span className="copy-value">
              <CopyValue label="Endpoint Key" value={endpoint.key} hidden />
              <button
                type="button"
                className="icon-button"
                aria-label="Refresh Endpoint Key"
                title="Refresh Endpoint Key; the old one stops working"
                onClick={() => onRefreshKey(endpoint.name)}
              >
                <RefreshCw size={14} />
              </button>
            </span>
          )}
        </td>
        <td title={started}>{started.slice("YYYY-".length)}</td>
        {managed ? (
          <td />
        ) : (
          <EndpointActions
            {...{ endpoint, judgingOpen, profileOpen, restarting, onStop, onDelete }}
            onToggleJudging={() => setJudgingOpen(!judgingOpen)}
            onToggleProfile={() => setProfileOpen(!profileOpen)}
            onToggleRestarting={() => setRestarting(!restarting)}
          />
        )}
      </tr>
      {endpoint.failure && (
        <FailureRow
          failure={endpoint.failure}
          columns={11}
          // A stopped one has no pod to read a log from.
          logUrl={stopped ? undefined : endpointLog(endpoint.name)}
        />
      )}
      {restarting && (
        <tr>
          <td colSpan={11}>
            <RestartForm
              endpoint={endpoint}
              onRestart={(gpuShare) => {
                setRestarting(false);
                onRestart(endpoint.name, gpuShare);
              }}
              onClose={() => setRestarting(false)}
            />
          </td>
        </tr>
      )}
      {judgingOpen && (
        <tr className="judging-open">
          <td colSpan={11}>
            <JudgingForm
              endpoint={endpoint}
              onSaved={onSaved}
              onClose={() => setJudgingOpen(false)}
            />
          </td>
        </tr>
      )}
      {profileOpen && (
        <tr className="judging-open">
          <td colSpan={11}>
            <ProfileForm
              endpoint={endpoint}
              onSaved={onSaved}
              onClose={() => setProfileOpen(false)}
            />
          </td>
        </tr>
      )}
    </>
  );
}

function EndpointActions({
  endpoint,
  judgingOpen,
  profileOpen,
  restarting,
  onToggleJudging,
  onToggleProfile,
  onToggleRestarting,
  onStop,
  onDelete,
}: {
  endpoint: Endpoint;
  judgingOpen: boolean;
  profileOpen: boolean;
  restarting: boolean;
  onToggleJudging: () => void;
  onToggleProfile: () => void;
  onToggleRestarting: () => void;
  onStop: (name: string) => void;
  onDelete: (name: string) => void;
}) {
  const stopped = endpoint.status === "stopped";
  return (
    <td className="actions">
      <button
        type="button"
        className={`button ghost small ${endpoint.judging.judged ? "judged" : ""}`}
        aria-expanded={judgingOpen}
        onClick={onToggleJudging}
      >
        <Gavel size={14} /> Judge
      </button>
      <button
        type="button"
        className="button ghost small"
        aria-expanded={profileOpen}
        onClick={onToggleProfile}
      >
        <Tags size={14} /> Profile
      </button>
      {(stopped || endpoint.status === "failed") && (
        <button
          type="button"
          className="button ghost small"
          aria-expanded={restarting}
          onClick={onToggleRestarting}
        >
          <RotateCcw size={14} /> Restart
        </button>
      )}
      {stopped ? (
        <button
          type="button"
          className="icon-button"
          aria-label={`Delete ${endpoint.name}`}
          title={`Delete ${endpoint.name}`}
          onClick={() => onDelete(endpoint.name)}
        >
          <Trash2 size={16} />
        </button>
      ) : (
        // A failed Endpoint's Stop clears its Kubernetes objects; only a stopped one is deleted.
        <button type="button" className="button ghost small" onClick={() => onStop(endpoint.name)}>
          <Square size={14} /> Stop
        </button>
      )}
    </td>
  );
}

/** A new GPU Share to restart on, or the stored one if left empty. */
function RestartForm({
  endpoint,
  onRestart,
  onClose,
}: {
  endpoint: Endpoint;
  onRestart: (gpuShare: string) => void;
  onClose: () => void;
}) {
  const [gpuShare, setGpuShare] = useState("");
  return (
    <form
      className="serve-form"
      onSubmit={(event) => {
        event.preventDefault();
        onRestart(gpuShare.trim());
      }}
    >
      <div className="field-grid">
        <GpuShareField
          id={`${endpoint.name}-gpu-share`}
          label="GPU Share"
          name="gpu_memory_utilization"
          stored={endpoint.gpu_share}
          value={gpuShare}
          onChange={setGpuShare}
        />
      </div>
      <div className="serve-actions">
        <button type="button" className="button ghost small" onClick={onClose}>
          Keep as it is
        </button>
        <button type="submit" className="button primary small">
          <RotateCcw size={14} /> Restart {endpoint.name}
        </button>
      </div>
    </form>
  );
}

/** The model to serve, its Endpoint name, the serving options, and how it drafts. */
function StartForm({ onStarted }: { onStarted: (name: string) => void }) {
  const schema = useApi<PublishedSchema>(SCHEMA).data;
  const models = useApi<RegisteredModel[]>(MODELS).data;
  const form = useMemo(() => schema && servingOptionsForm(schema), [schema]);
  const [model, setModel] = useState("");
  const [name, setName] = useState("");
  const [speculative, setSpeculative] = useState<Speculative | null>(null);
  const [harnessOptions, setHarnessOptions] = useState<HarnessOptions>(NO_HARNESSES);
  const [values, setValues] = useState<FormValues>({ fields: {}, more: {} });
  const [errors, setErrors] = useState<ReturnType<typeof placeErrors>>();
  const [busy, setBusy] = useState(false);

  if (!schema || !form) return <LoaderCircle className="spin" size={16} />;
  const nameErrors = errors?.byName.name;

  async function start(form: FormSection) {
    setBusy(true);
    setErrors(undefined);
    const body = {
      model: model.trim(),
      name: name.trim(),
      ...pipelineRequestFromForm(form, values),
      ...(speculative && { speculative }),
      ...changedHarnessOptions(harnessOptions),
    };
    try {
      const started = await callApi<Endpoint>(ENDPOINTS, body);
      onStarted(started.name);
    } catch (failure) {
      const detail = failure instanceof ApiError ? failure.detail : undefined;
      // FastAPI puts the body's fields under `body`.
      const located = Array.isArray(detail)
        ? (detail as FieldError[]).map((e) => ({ ...e, loc: e.loc.slice(1) }))
        : undefined;
      const message = errorMessage(failure);
      // A conflict is the name being taken.
      const taken = failure instanceof ApiError && failure.status === 409;
      setErrors(
        taken
          ? { byName: { name: [message] }, unplaced: [] }
          : located
            ? placeErrors(form, located)
            : { byName: {}, unplaced: [message] },
      );
    }
    setBusy(false);
  }

  return (
    <form
      className="card serve-form"
      onSubmit={(event) => {
        event.preventDefault();
        start(form);
      }}
    >
      {errors?.unplaced.map((message) => (
        <p key={message} className="banner danger" role="alert">
          <CircleAlert size={16} /> {message}
        </p>
      ))}
      <div className="field-grid">
        <div className="field">
          <label className="field-label" htmlFor="served-model">
            Model <code>model</code>
          </label>
          <ModelPicker
            id="served-model"
            label="Model"
            value={model}
            // Our Model Versions first, then open-source models.
            references={["model:", "hf:"]}
            catalog={{ ...NO_CATALOG, models: models ?? [] }}
            onChange={setModel}
          />
        </div>
        <div className="field">
          <label className="field-label" htmlFor="endpoint-name">
            Endpoint name <code>name</code>
          </label>
          <input
            id="endpoint-name"
            value={name}
            autoComplete="off"
            aria-describedby={nameErrors ? "endpoint-name-error" : undefined}
            onChange={(event) => setName(event.target.value)}
          />
          {nameErrors && (
            <p className="field-error" id="endpoint-name-error" role="alert">
              {nameErrors.join("; ")}
            </p>
          )}
        </div>
      </div>
      <FormSectionView
        section={form}
        values={values}
        errors={errors?.byName ?? {}}
        catalog={NO_CATALOG}
        onChange={setValues}
      />
      <SpeculatorPicker
        models={models ?? []}
        model={model}
        schema={schema.$defs.Speculative ?? {}}
        results={schema.acceleration_benchmark?.results["speculative.method"]}
        value={speculative}
        onChange={setSpeculative}
      />
      <HarnessSection value={harnessOptions} onChange={setHarnessOptions} />
      <EndpointPreview
        spec={
          model.trim()
            ? {
                model: model.trim(),
                ...pipelineRequestFromForm(form, values),
                ...(speculative && { speculative }),
              }
            : undefined
        }
      />
      <div className="serve-actions">
        <button type="submit" className="button primary" disabled={busy}>
          {busy ? <LoaderCircle className="spin" size={16} /> : <Play size={16} />}
          Start
        </button>
      </div>
    </form>
  );
}
