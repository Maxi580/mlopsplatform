import { Plus, X } from "lucide-react";
import { useState } from "react";
import { callApi, errorMessage } from "../api";
import { endpointProfile } from "../apiPaths";
import type { Endpoint, EndpointProfile } from "./endpoint";

/** An Endpoint's tags and notes, which the Router chooses by, and what the API derived about it;
 * built only while open, so closing discards its edits. */
export default function ProfileForm({
  endpoint,
  onSaved,
  onClose,
}: {
  endpoint: Endpoint;
  onSaved: (text: string, failed: boolean) => Promise<void>;
  onClose: () => void;
}) {
  const [profile, setProfile] = useState<EndpointProfile>(endpoint.profile);
  const [tag, setTag] = useState("");
  const { parameter_count, tools, max_model_len } = endpoint.derived;
  const setNote = (index: number, change: Partial<EndpointProfile["notes"][number]>) =>
    setProfile({
      ...profile,
      notes: profile.notes.map((note, at) => (at === index ? { ...note, ...change } : note)),
    });

  function addTag() {
    const added = tag.trim();
    if (added && !profile.tags.includes(added))
      setProfile({ ...profile, tags: [...profile.tags, added] });
    setTag("");
  }

  async function save() {
    try {
      await callApi(endpointProfile(endpoint.name), profile, "PUT");
      // Closes once the list has what was saved, as reopening starts from the list.
      await onSaved(`Saved the Profile of ${endpoint.name}`, false);
      onClose();
    } catch (failure) {
      await onSaved(errorMessage(failure), true);
    }
  }

  return (
    <div className="judging-form">
      <h3>Profile:</h3>
      <p className="muted">
        What this Endpoint is good at; the Router's Decision Model reads it to choose.
      </p>
      <div className="profile-tags">
        {profile.tags.map((found) => (
          <span key={found} className="chip">
            {found}
            <button
              type="button"
              className="icon-button"
              aria-label={`Remove tag ${found}`}
              onClick={() =>
                setProfile({ ...profile, tags: profile.tags.filter((t) => t !== found) })
              }
            >
              <X size={12} />
            </button>
          </span>
        ))}
        <input
          aria-label="New tag"
          placeholder="Add a tag, e.g. sql"
          value={tag}
          onChange={(event) => setTag(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter") {
              event.preventDefault();
              addTag();
            }
          }}
        />
        <button type="button" className="button ghost small" onClick={addTag}>
          Add tag
        </button>
      </div>
      {profile.notes.map((note, index) => (
        // Notes have no IDs, and only this form reorders them.
        // biome-ignore lint/suspicious/noArrayIndexKey: see above.
        <div key={index} className="profile-note">
          <input
            aria-label={`Label of note ${index + 1}`}
            placeholder="Label, e.g. Strengths"
            value={note.label}
            onChange={(event) => setNote(index, { label: event.target.value })}
          />
          <textarea
            aria-label={`Text of note ${index + 1}`}
            rows={2}
            value={note.text}
            onChange={(event) => setNote(index, { text: event.target.value })}
          />
          <button
            type="button"
            className="icon-button"
            aria-label={`Remove note ${index + 1}`}
            onClick={() =>
              setProfile({ ...profile, notes: profile.notes.filter((_, at) => at !== index) })
            }
          >
            <X size={14} />
          </button>
        </div>
      ))}
      <button
        type="button"
        className="button ghost small"
        onClick={() =>
          setProfile({ ...profile, notes: [...profile.notes, { label: "", text: "" }] })
        }
      >
        <Plus size={14} /> Add note
      </button>
      <dl className="profile-derived">
        <dt>Parameters</dt>
        <dd>{parameter_count ? `${(parameter_count / 1e9).toFixed(1)}B` : "unknown"}</dd>
        <dt>Calls tools</dt>
        <dd>{tools ? "yes" : "no"}</dd>
        <dt>Max model length</dt>
        <dd>{max_model_len ?? "unknown"}</dd>
      </dl>
      <button type="button" className="button primary small judging-save" onClick={save}>
        Save
      </button>
    </div>
  );
}
