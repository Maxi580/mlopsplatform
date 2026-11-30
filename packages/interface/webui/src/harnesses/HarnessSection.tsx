import { ArrowDown, ArrowUp, CircleAlert, GripVertical, Plus, X } from "lucide-react";
import { useState } from "react";
import { useApi } from "../api";
import { HARNESSES } from "../apiPaths";
import { HARNESS_LIMIT_DEFAULTS, HARNESS_LIMITS } from "../config";
import type { HarnessOptions } from "../serving/endpoint";
import { RoleBadges } from "./HarnessesPage";
import type { Harness } from "./harness";

export const NO_HARNESSES: HarnessOptions = {
  system_prompt: "",
  harnesses: [],
  harness_limits: HARNESS_LIMIT_DEFAULTS,
};

/** The options that differ from an Endpoint without Harnesses, so a start sends only those. */
export function changedHarnessOptions(options: HarnessOptions): Partial<HarnessOptions> {
  const changed: Partial<HarnessOptions> = {};
  if (options.system_prompt) changed.system_prompt = options.system_prompt;
  if (options.harnesses.length) changed.harnesses = options.harnesses;
  const limits = Object.entries(options.harness_limits).filter(
    ([key, value]) => HARNESS_LIMIT_DEFAULTS[key as keyof typeof HARNESS_LIMIT_DEFAULTS] !== value,
  );
  if (limits.length) changed.harness_limits = Object.fromEntries(limits);
  return changed;
}

/** An Endpoint's system prompt, its Harnesses in the order they run, and its limits. */
export default function HarnessSection({
  value,
  onChange,
  error,
}: {
  value: HarnessOptions;
  onChange: (value: HarnessOptions) => void;
  error?: string;
}) {
  const listed = useApi<Harness[]>(HARNESSES).data ?? [];
  const [adding, setAdding] = useState("");
  const [dragged, setDragged] = useState<number>();
  const byName = Object.fromEntries(listed.map((harness) => [harness.name, harness]));
  const addable = listed.filter((harness) => !value.harnesses.includes(harness.name));

  const setHarnesses = (harnesses: string[]) => onChange({ ...value, harnesses });
  function move(from: number, to: number) {
    const harnesses = [...value.harnesses];
    const [moved] = harnesses.splice(from, 1);
    harnesses.splice(to, 0, moved);
    setHarnesses(harnesses);
  }

  return (
    <fieldset className="harness-section">
      <legend>Harnesses</legend>
      <p className="muted">
        What runs around the model on every chat and completion request, in this order: each{" "}
        <code>@prepare</code>, the model with every <code>@tool</code> and each{" "}
        <code>@context</code> before every model call, then each <code>@check</code> on the final
        answer.
      </p>
      {error && (
        <p className="banner danger" role="alert">
          <CircleAlert size={16} /> {error}
        </p>
      )}
      <label className="field">
        <span className="field-label">
          Endpoint system prompt <code>system_prompt</code>
        </span>
        <textarea
          rows={3}
          value={value.system_prompt}
          onChange={(event) => onChange({ ...value, system_prompt: event.target.value })}
        />
      </label>

      <ol className="harness-order" aria-label="Harnesses in order">
        {value.harnesses.map((name, index) => (
          <li
            key={name}
            draggable
            className={dragged === index ? "dragging" : undefined}
            onDragStart={() => setDragged(index)}
            onDragOver={(event) => event.preventDefault()}
            onDrop={() => {
              if (dragged !== undefined) move(dragged, index);
              setDragged(undefined);
            }}
          >
            <GripVertical size={14} className="muted" aria-hidden="true" />
            <span className="harness-order-name">
              <strong>{name}</strong>
              {byName[name] && <RoleBadges harness={byName[name]} />}
              <span className="muted">{byName[name]?.description}</span>
            </span>
            <button
              type="button"
              className="icon-button"
              aria-label={`Move ${name} up`}
              disabled={index === 0}
              onClick={() => move(index, index - 1)}
            >
              <ArrowUp size={14} />
            </button>
            <button
              type="button"
              className="icon-button"
              aria-label={`Move ${name} down`}
              disabled={index === value.harnesses.length - 1}
              onClick={() => move(index, index + 1)}
            >
              <ArrowDown size={14} />
            </button>
            <button
              type="button"
              className="icon-button"
              aria-label={`Remove ${name}`}
              onClick={() => setHarnesses(value.harnesses.filter((found) => found !== name))}
            >
              <X size={14} />
            </button>
          </li>
        ))}
      </ol>
      <div className="harness-add">
        <select
          aria-label="Harness to add"
          value={adding}
          onChange={(event) => setAdding(event.target.value)}
        >
          <option value="">Pick a Harness</option>
          {addable.map((harness) => (
            <option key={harness.name} value={harness.name}>
              {harness.name}: {harness.description}
            </option>
          ))}
        </select>
        <button
          type="button"
          className="button ghost small"
          disabled={!adding}
          onClick={() => {
            setHarnesses([...value.harnesses, adding]);
            setAdding("");
          }}
        >
          <Plus size={14} /> Add
        </button>
      </div>

      <div className="field-grid">
        {Object.entries(HARNESS_LIMITS).map(([key, label]) => (
          <label key={key} className="field">
            <span className="field-label">
              {label} <code>{key}</code>
            </span>
            <input
              type="number"
              min={key === "subagent_depth" ? 0 : 1}
              value={
                value.harness_limits[key] ??
                HARNESS_LIMIT_DEFAULTS[key as keyof typeof HARNESS_LIMITS]
              }
              onChange={(event) =>
                onChange({
                  ...value,
                  harness_limits: { ...value.harness_limits, [key]: Number(event.target.value) },
                })
              }
            />
          </label>
        ))}
      </div>
    </fieldset>
  );
}
