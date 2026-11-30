import { Check, CircleAlert, ClipboardCopy, LoaderCircle, Plus, Upload } from "lucide-react";
import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { callApi, errorMessage, useApi } from "../api";
import { HARNESS_GUIDE, HARNESS_TEMPLATE, HARNESSES } from "../apiPaths";
import { HARNESS_LIST_REFRESH_MS, HARNESS_ROLES } from "../config";
import { formatSeconds } from "../serving/endpoint";
import { fetchText, type Harness, rolesOf, toolsOf } from "./harness";

/** Every Harness with what it does and how its calls went; new ones start here. */
export default function HarnessesPage() {
  const harnesses = useApi<Harness[]>(HARNESSES, HARNESS_LIST_REFRESH_MS);
  const [creating, setCreating] = useState(false);
  const [copied, setCopied] = useState(false);
  const [error, setError] = useState<string>();

  async function copyGuide() {
    try {
      await navigator.clipboard.writeText(await fetchText(HARNESS_GUIDE));
      setCopied(true);
    } catch (failure) {
      setError(errorMessage(failure));
    }
  }

  return (
    <>
      <header className="page-header">
        <div>
          <h1>Harnesses</h1>
          <p className="muted">
            Python files an Endpoint runs around its model: <code>@prepare</code> rewrites each
            request, <code>@context</code> shapes the messages before every model call,{" "}
            <code>@tool</code>s are what the model may call, and <code>@check</code>s pass, retry or
            block the answer. Pick them per Endpoint on the Serving tab.
          </p>
        </div>
        <div className="header-actions">
          <button type="button" className="button ghost" onClick={copyGuide}>
            {copied ? <Check size={16} /> : <ClipboardCopy size={16} />} Copy guide for your LLM
          </button>
          <button type="button" className="button primary" onClick={() => setCreating(true)}>
            <Plus size={16} /> New Harness
          </button>
        </div>
      </header>

      {(error || harnesses.error) && (
        <p className="banner danger">
          <CircleAlert size={16} /> {error ?? harnesses.error?.message}
        </p>
      )}
      {creating && <NewHarnessForm onClose={() => setCreating(false)} />}
      {!harnesses.data && !harnesses.error && <LoaderCircle className="spin" size={16} />}
      {harnesses.data?.length === 0 && <p className="muted">No Harnesses yet.</p>}
      {!!harnesses.data?.length && (
        <div className="card table-card">
          <table className="harness-table">
            <thead>
              <tr>
                {["Harness", "Roles", "Tools", "Endpoints", "Calls", "Success", "Median"].map(
                  (column) => (
                    <th key={column}>{column}</th>
                  ),
                )}
              </tr>
            </thead>
            <tbody>
              {harnesses.data.map((harness) => (
                <HarnessRow key={harness.name} harness={harness} />
              ))}
            </tbody>
          </table>
        </div>
      )}
    </>
  );
}

function HarnessRow({ harness }: { harness: Harness }) {
  const overview = harness.overview;
  return (
    <tr>
      <td>
        <Link to={`/harnesses/${harness.name}`}>{harness.name}</Link>
        {harness.built_in && <span className="badge">built-in</span>}
        <div className="muted">{harness.description}</div>
      </td>
      <td>
        <RoleBadges harness={harness} />
      </td>
      <td>
        {toolsOf(harness)
          .map((tool) => tool.name)
          .join(", ") || "—"}
      </td>
      <td>
        {harness.endpoints.map((name) => (
          <Link key={name} to={`/serving/${name}`} className="endpoint-link">
            {name}
          </Link>
        ))}
        {!harness.endpoints.length && "—"}
      </td>
      <td>{overview?.calls ?? 0}</td>
      <td title={overview ? `${overview.failures} failed` : undefined}>
        {overview?.success_share == null ? "—" : `${Math.round(overview.success_share * 100)}%`}
      </td>
      <td>
        {overview?.median_duration_ms == null
          ? "—"
          : formatSeconds(overview.median_duration_ms / 1000)}
      </td>
    </tr>
  );
}

export function RoleBadges({ harness }: { harness: Harness }) {
  return (
    <span className="role-badges">
      {rolesOf(harness).map((role) => (
        <span key={role} className={`badge role-${role}`}>
          {HARNESS_ROLES[role]}
        </span>
      ))}
    </span>
  );
}

/** A name, and the empty template or an uploaded file; a file that doesn't load says why. */
function NewHarnessForm({ onClose }: { onClose: () => void }) {
  const navigate = useNavigate();
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [file, setFile] = useState<File>();
  const [error, setError] = useState<string>();
  const [busy, setBusy] = useState(false);

  async function create() {
    setBusy(true);
    setError(undefined);
    try {
      const code = file ? await file.text() : await fetchText(HARNESS_TEMPLATE);
      await callApi(HARNESSES, { name: name.trim(), description, code });
      navigate(`/harnesses/${name.trim()}`, { state: { editing: true } });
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
        create();
      }}
    >
      <h2>New Harness</h2>
      {error && <pre className="python-error">{error}</pre>}
      <div className="field-grid">
        <label className="field">
          <span className="field-label">Name</span>
          <input value={name} required onChange={(event) => setName(event.target.value)} />
        </label>
        <label className="field">
          <span className="field-label">Description</span>
          <input value={description} onChange={(event) => setDescription(event.target.value)} />
        </label>
        <label className="field">
          <span className="field-label">Start from</span>
          <span className="upload-field">
            <Upload size={14} /> {file ? file.name : "the empty template, or upload a .py file"}
            <input
              type="file"
              accept=".py,text/x-python"
              aria-label="Upload a Python file"
              onChange={(event) => setFile(event.target.files?.[0])}
            />
          </span>
        </label>
      </div>
      <div className="serve-actions">
        <button type="button" className="button ghost small" onClick={onClose}>
          Cancel
        </button>
        <button type="submit" className="button primary small" disabled={busy || !name.trim()}>
          {busy ? <LoaderCircle className="spin" size={14} /> : <Plus size={14} />} Create
        </button>
      </div>
    </form>
  );
}
