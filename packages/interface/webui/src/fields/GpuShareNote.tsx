import { useApi } from "../api";
import { GPU } from "../apiPaths";
import { formatShare } from "./numbers";

/** Below a GPU Share field: what it means, and up to where it is safe. */
export default function GpuShareNote({ id, hint }: { id: string; hint?: string }) {
  const gpu = useApi<{ recommended_max: number }>(GPU).data;
  return (
    <>
      {hint && (
        <p className="muted field-note" id={id}>
          {hint}
        </p>
      )}
      {gpu && (
        <p className="muted field-note">Recommended max: {formatShare(gpu.recommended_max)}</p>
      )}
    </>
  );
}
