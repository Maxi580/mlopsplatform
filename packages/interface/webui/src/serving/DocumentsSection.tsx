import { CircleAlert, Download, LoaderCircle, Trash2, Upload } from "lucide-react";
import { useState } from "react";
import { callApi, errorMessage, useApi } from "../api";
import { endpointDocument, endpointDocuments } from "../apiPaths";
import { formatBytes } from "../formatBytes";
import type { EndpointDocument } from "./endpoint";

/** The Endpoint's Documents: listed, uploaded, downloaded as text and deleted, in any state. */
export default function DocumentsSection({ name }: { name: string }) {
  const documents = useApi<EndpointDocument[]>(endpointDocuments(name));
  const [warnings, setWarnings] = useState<string[]>([]);
  const [error, setError] = useState<string>();
  const [uploading, setUploading] = useState(false);
  // No Endpoint of the name, e.g. one deleted meanwhile.
  if (documents.error?.status === 404) return null;

  async function upload(files: File[]) {
    if (!files.length) return;
    const form = new FormData();
    for (const file of files) form.append("files", file);
    setUploading(true);
    setError(undefined);
    try {
      const saved = await callApi<(EndpointDocument & { warnings: string[] })[]>(
        endpointDocuments(name),
        form,
      );
      setWarnings(saved.flatMap((found) => found.warnings.map((w) => `${found.name}: ${w}`)));
    } catch (failure) {
      setError(errorMessage(failure));
    }
    setUploading(false);
    documents.reload();
  }

  async function remove(document: string) {
    setError(undefined);
    try {
      await callApi(endpointDocument(name, document), undefined, "DELETE");
    } catch (failure) {
      setError(errorMessage(failure));
    }
    documents.reload();
  }

  return (
    <section className="storage-section">
      <h2>
        Documents{" "}
        <label className="button small ghost">
          {uploading ? <LoaderCircle className="spin" size={16} /> : <Upload size={16} />} Upload
          <input
            type="file"
            multiple
            className="visually-hidden"
            aria-label="Upload files"
            disabled={uploading}
            onChange={(event) => {
              upload([...(event.target.files ?? [])]);
              event.target.value = "";
            }}
          />
        </label>
      </h2>
      <p className="muted">
        Text files and PDFs the model gets on every request: in its system prompt while they fit in
        half its context, else through file tools or the passages that match the question. Only
        their text is kept; changes apply from the next request.
      </p>
      {(error || documents.error) && (
        <p className="banner danger" role="alert">
          <CircleAlert size={16} /> {error ?? documents.error?.message}
        </p>
      )}
      {warnings.map((warning) => (
        <p key={warning} className="banner warning">
          <CircleAlert size={16} /> {warning}
        </p>
      ))}
      {documents.data?.length === 0 && <p className="muted">No Documents yet.</p>}
      {!!documents.data?.length && (
        <div className="card table-card">
          <table>
            <thead>
              <tr>
                {["Name", "Type", "Pages", "Size", "Characters", "Uploaded"].map((column) => (
                  <th key={column}>{column}</th>
                ))}
                <th aria-label="Actions" />
              </tr>
            </thead>
            <tbody>
              {documents.data.map((document) => (
                <tr key={document.name}>
                  <td>{document.name}</td>
                  <td>{document.type === "pdf" ? "text from PDF" : "text"}</td>
                  <td>{document.pages ?? "–"}</td>
                  <td>{formatBytes(document.size)}</td>
                  <td>{document.characters.toLocaleString()}</td>
                  <td>
                    {new Date(document.uploaded_at).toLocaleString()} by {document.uploaded_by}
                  </td>
                  <td className="actions">
                    <a
                      className="button small ghost"
                      href={endpointDocument(name, document.name)}
                      download
                    >
                      <Download size={16} /> Download
                    </a>
                    <button
                      type="button"
                      className="button small ghost"
                      onClick={() => remove(document.name)}
                    >
                      <Trash2 size={16} /> Delete
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
