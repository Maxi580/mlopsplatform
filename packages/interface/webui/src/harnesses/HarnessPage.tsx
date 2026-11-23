import {
  ArrowLeft,
  CircleAlert,
  LoaderCircle,
  Pencil,
  RotateCcw,
  Save,
  Trash2,
  Upload,
} from "lucide-react";
import { useState } from "react";
import { Link, useLocation, useNavigate, useParams } from "react-router-dom";
import { callApi, errorMessage, useApi } from "../api";
import { harnessByName, harnessFailedCalls, restoreHarness } from "../apiPaths";
import { HARNESS_CHECK_MODES } from "../config";
import { RoleBadges } from "./HarnessesPage";
import { type FailedCall, type Harness, toolsOf } from "./harness";
import { CodeEditor, CodeView } from "./PythonCode";

type Notice = { text: string; failed: boolean };

/** One Harness: its code, what the model sees of its tools and its failed calls; or its editor. */
export default function HarnessPage() {
  const { name = "" } = useParams();
  const location = useLocation();
  const navigate = useNavigate();
  const harness = useApi<Harness>(harnessByName(name));
  const failed = useApi<FailedCall[]>(harnessFailedCalls(name));
  // A Harness just created opens in its editor.
  const [editing, setEditing] = useState(!!location.state?.editing);
  const [notice, setNotice] = useState<Notice>();

  async function remove() {
    try {
      await callApi(harnessByName(name), undefined, "DELETE");
      navigate("/harnesses");
    } catch (failure) {
      setNotice({ text: errorMessage(failure), failed: true });
    }
  }

  async function restore() {
    try {
      await callApi(restoreHarness(name), {});
      setNotice({ text: `Restored ${name} as it shipped`, failed: false });
      harness.reload();
    } catch (failure) {
      setNotice({ text: errorMessage(failure), failed: true });
    }
  }

  const found = harness.data;
  return (
    <>
      <header className="page-header">
        <div>
          <Link to="/harnesses" className="muted">
            <ArrowLeft size={14} /> Harnesses
          </Link>
          <h1>
            {name} {found?.built_in && <span className="badge">built-in</span>}
          </h1>
          {found && <p className="muted">{found.description}</p>}
        </div>
        {found && !editing && (
          <div className="header-actions">
            <button type="button" className="button ghost" onClick={() => setEditing(true)}>
              <Pencil size={16} /> Edit
            </button>
            {found.built_in && (
              <button type="button" className="button ghost" onClick={restore}>
                <RotateCcw size={16} /> Restore default
              </button>
            )}
            <button
              type="button"
              className="button ghost danger"
              disabled={found.endpoints.length > 0}
              title={
                found.endpoints.length
                  ? `Used by Endpoint ${found.endpoints.join(", ")}; remove it there first`
                  : undefined
              }
              onClick={remove}
            >
              <Trash2 size={16} /> Delete
            </button>
          </div>
        )}
      </header>

      {notice && (
        <p className={`banner ${notice.failed ? "danger" : "success"}`}>
          {notice.failed && <CircleAlert size={16} />} {notice.text}
        </p>
      )}
      {harness.error && (
        <p className="banner danger">
          <CircleAlert size={16} /> {harness.error.message}
        </p>
      )}
      {!found && !harness.error && <LoaderCircle className="spin" size={16} />}
      {found && editing && (
        <HarnessEditor
          harness={found}
          onSaved={() => {
            setEditing(false);
            setNotice({
              text: `Saved ${name}; Endpoints use it from their next request`,
              failed: false,
            });
            harness.reload();
          }}
          onClose={() => setEditing(false)}
        />
      )}
      {found && !editing && (
        <>
          <dl className="harness-facts">
            <dt>Roles</dt>
            <dd>
              <RoleBadges harness={found} />
            </dd>
            <dt>Checks</dt>
            <dd>
              {found.check_mode === "whole"
                ? `whole answer, up to ${found.max_retries} retries`
                : `stream, windows of ${found.window_size} characters`}
            </dd>
            <dt>Secrets</dt>
            <dd>{found.secret_names.join(", ") || "none"}</dd>
            <dt>Used by</dt>
            <dd>
              {found.endpoints.map((endpoint) => (
                <Link key={endpoint} to={`/serving/${endpoint}`} className="endpoint-link">
                  {endpoint}
                </Link>
              ))}
              {!found.endpoints.length && "no Endpoint"}
            </dd>
          </dl>
          <section className="storage-section">
            <h2>Code</h2>
            <CodeView code={found.code} />
          </section>
          <ModelView harness={found} />
          <FailedCalls calls={failed.data} />
        </>
      )}
    </>
  );
}

/** Each tool as the model sees it: its name, description and the JSON Schema of its arguments. */
function ModelView({ harness }: { harness: Harness }) {
  const tools = toolsOf(harness);
  if (!tools.length) return null;
  return (
    <section className="storage-section">
      <h2>What the model sees</h2>
      {tools.map((tool) => (
        <div key={tool.name} className="card tool-card">
          <h3>
            <code>{tool.name}</code>
          </h3>
          <p>{tool.description}</p>
          <pre className="code-view">{JSON.stringify(tool.parameters, null, 2)}</pre>
        </div>
      ))}
    </section>
  );
}

function FailedCalls({ calls }: { calls?: FailedCall[] }) {
  return (
    <section className="storage-section">
      <h2>Failed calls</h2>
      {calls?.length === 0 && <p className="muted">None in the last 30 days.</p>}
      {!!calls?.length && (
        <div className="card table-card">
          <table className="harness-table">
            <thead>
              <tr>
                {["Time", "Endpoint", "Function", "Error", "Printed"].map((column) => (
                  <th key={column}>{column}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {calls.map((call) => (
                <tr key={call.id}>
                  <td title={call.time}>{call.time.slice(0, 19).replace("T", " ")}</td>
                  <td>
                    {/* The request it failed in, in its Endpoint's requests list. */}
                    <Link
                      to={`/serving/${call.endpoint}${call.trace_id ? `?trace=${call.trace_id}` : ""}`}
                    >
                      {call.endpoint}
                    </Link>
                  </td>
                  <td>
                    <code>{call.function}</code> <span className="muted">{call.role}</span>
                  </td>
                  <td>
                    <pre className="python-error">{call.error}</pre>
                  </td>
                  <td>{call.output ? <pre className="code-view">{call.output}</pre> : "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

/** The settings, the code and write-only secrets; a save the Runner refuses shows why in place. */
function HarnessEditor({
  harness,
  onSaved,
  onClose,
}: {
  harness: Harness;
  onSaved: () => void;
  onClose: () => void;
}) {
  const [settings, setSettings] = useState({
    description: harness.description,
    check_mode: harness.check_mode,
    max_retries: String(harness.max_retries),
    window_size: String(harness.window_size),
  });
  const [code, setCode] = useState(harness.code);
  // Secret name -> its new value; null removes it. Stored values are never shown.
  const [secrets, setSecrets] = useState<Record<string, string | null>>({});
  const [newSecret, setNewSecret] = useState({ name: "", value: "" });
  const [error, setError] = useState<string>();
  const [busy, setBusy] = useState(false);

  async function save() {
    setBusy(true);
    setError(undefined);
    const added = newSecret.name ? { [newSecret.name]: newSecret.value } : {};
    try {
      await callApi(
        harnessByName(harness.name),
        {
          ...settings,
          max_retries: Number(settings.max_retries),
          window_size: Number(settings.window_size),
          code,
          secrets: { ...secrets, ...added },
        },
        "PUT",
      );
      onSaved();
    } catch (failure) {
      setError(errorMessage(failure));
    }
    setBusy(false);
  }

  const set = (key: keyof typeof settings) => (value: string) =>
    setSettings({ ...settings, [key]: value });
  const kept = [...harness.secret_names, ...Object.keys(secrets)].filter(
    (name, index, names) => names.indexOf(name) === index && secrets[name] !== null,
  );
  return (
    <form
      className="card serve-form"
      onSubmit={(event) => {
        event.preventDefault();
        save();
      }}
    >
      <div className="field-grid">
        <label className="field wide">
          <span className="field-label">Description</span>
          <input
            value={settings.description}
            onChange={(e) => set("description")(e.target.value)}
          />
        </label>
        <label className="field">
          <span className="field-label">Check mode</span>
          <select
            value={settings.check_mode}
            onChange={(event) => set("check_mode")(event.target.value)}
          >
            {Object.entries(HARNESS_CHECK_MODES).map(([mode, label]) => (
              <option key={mode} value={mode}>
                {label}
              </option>
            ))}
          </select>
        </label>
        {settings.check_mode === "whole" ? (
          <label className="field">
            <span className="field-label">Max retries</span>
            <input
              type="number"
              min={0}
              value={settings.max_retries}
              onChange={(event) => set("max_retries")(event.target.value)}
            />
          </label>
        ) : (
          <label className="field">
            <span className="field-label">Window size (characters)</span>
            <input
              type="number"
              min={1}
              value={settings.window_size}
              onChange={(event) => set("window_size")(event.target.value)}
            />
          </label>
        )}
      </div>

      <div className="field">
        <span className="field-label">
          Code
          <label className="upload-field">
            <Upload size={14} /> Upload
            <input
              type="file"
              accept=".py,text/x-python"
              aria-label="Upload a Python file"
              onChange={async (event) => {
                const file = event.target.files?.[0];
                if (file) setCode(await file.text());
              }}
            />
          </label>
        </span>
        <CodeEditor code={code} label="Code" onChange={setCode} />
        {error && (
          <pre className="python-error" role="alert">
            {error}
          </pre>
        )}
      </div>

      <div className="field">
        <span className="field-label">Secrets, handed to the code as environment variables</span>
        <ul className="secret-list">
          {kept.map((name) => (
            <li key={name}>
              <code>{name}</code>
              {secrets[name] ? <span className="muted"> new value</span> : null}
              <button
                type="button"
                className="button ghost small"
                onClick={() => setSecrets({ ...secrets, [name]: null })}
              >
                Remove
              </button>
            </li>
          ))}
        </ul>
        <div className="secret-row">
          <input
            aria-label="Secret name"
            placeholder="NAME"
            value={newSecret.name}
            onChange={(event) => setNewSecret({ ...newSecret, name: event.target.value })}
          />
          <input
            aria-label="Secret value"
            type="password"
            placeholder="value"
            autoComplete="off"
            value={newSecret.value}
            onChange={(event) => setNewSecret({ ...newSecret, value: event.target.value })}
          />
        </div>
      </div>

      <div className="serve-actions">
        <button type="button" className="button ghost small" onClick={onClose}>
          Cancel
        </button>
        <button type="submit" className="button primary small" disabled={busy}>
          {busy ? <LoaderCircle className="spin" size={14} /> : <Save size={14} />} Save
        </button>
      </div>
    </form>
  );
}
