import { HARNESS_ROLES } from "../config";

export type Role = keyof typeof HARNESS_ROLES;

// What the Runner found in a Harness's code; a tool also has the JSON Schema the model sees.
export type HarnessFunction = {
  name: string;
  role: Role;
  description: string;
  parameters?: Record<string, unknown>;
};

export type HarnessOverview = {
  calls: number;
  success_share: number | null;
  failures: number;
  median_duration_ms: number | null;
};

// What `GET /harnesses` answers for each Harness; one Harness alone comes without its overview.
export type Harness = {
  name: string;
  description: string;
  check_mode: "whole" | "stream";
  max_retries: number;
  window_size: number;
  code: string;
  functions: HarnessFunction[];
  secret_names: string[];
  built_in: boolean;
  endpoints: string[];
  overview?: HarnessOverview;
};

export type FailedCall = {
  id: number;
  time: string;
  endpoint: string;
  trace_id: string | null;
  role: Role | "subagent";
  function: string;
  duration_ms: number;
  error: string | null;
  output: string;
};

/** The roles the Harness's functions have, in the order the Endpoint Proxy runs them. */
export function rolesOf(harness: Harness): Role[] {
  const roles = new Set(harness.functions.map((found) => found.role));
  return (Object.keys(HARNESS_ROLES) as Role[]).filter((role) => roles.has(role));
}

export function toolsOf(harness: Harness): HarnessFunction[] {
  return harness.functions.filter((found) => found.role === "tool");
}

/** A text the API answers, such as the guide or the template. */
export async function fetchText(path: string): Promise<string> {
  const response = await fetch(path, { method: "GET", credentials: "same-origin" });
  if (!response.ok) throw new Error(`The API answered ${response.status}`);
  return response.text();
}
