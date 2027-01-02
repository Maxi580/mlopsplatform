import { useApi } from "../api";
import { SCHEMA } from "../apiPaths";
import { GPU_SHARE_FIELD } from "../config";
import GpuShareNote from "./GpuShareNote";
import NumberInput from "./NumberInput";

type Schema = {
  $defs?: { EndpointOptions?: { properties?: Record<string, { description?: string }> } };
};

/** A new GPU Share for a Restart: empty keeps `stored`; says what it means below it. */
export default function GpuShareField({
  id,
  stored,
  value,
  onChange,
}: {
  id: string;
  stored: number;
  value: string;
  onChange: (value: string) => void;
}) {
  const schema = useApi<Schema>(SCHEMA).data;
  const hint = schema?.$defs?.EndpointOptions?.properties?.[GPU_SHARE_FIELD]?.description;
  return (
    <div className="field">
      <label className="field-label" htmlFor={id}>
        GPU Share <code>{GPU_SHARE_FIELD}</code>
      </label>
      <NumberInput
        id={id}
        label="GPU Share"
        value={value}
        from={String(stored)}
        placeholder={String(stored)}
        bounds={{ exclusiveMinimum: 0, maximum: 1 }}
        aria-describedby={`${id}-info`}
        onChange={onChange}
      />
      <GpuShareNote id={`${id}-info`} hint={hint} />
    </div>
  );
}
