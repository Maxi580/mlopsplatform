import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { fakeApi, renderApp } from "../testApi";
import type { Harness } from "./harness";

const WEATHER: Harness = {
  name: "weather",
  description: "Says the weather.",
  check_mode: "whole",
  max_retries: 2,
  window_size: 200,
  code: '@tool\ndef weather(city: str) -> str:\n    """Says the weather."""\n    return "sunny"\n',
  functions: [
    {
      name: "weather",
      role: "tool",
      description: "Says the weather.",
      parameters: { type: "object", properties: { city: { type: "string" } } },
    },
    { name: "short", role: "check", description: "" },
  ],
  secret_names: ["API_TOKEN"],
  built_in: false,
  endpoints: ["chat"],
  overview: { calls: 4, success_share: 0.75, failures: 1, median_duration_ms: 120 },
};
const JSON_ENFORCER: Harness = {
  ...WEATHER,
  name: "json-enforcer",
  description: "Makes the answer JSON.",
  functions: [
    { name: "ask_for_json", role: "prepare", description: "" },
    { name: "matches_schema", role: "check", description: "" },
  ],
  built_in: true,
  endpoints: [],
  overview: { calls: 0, success_share: null, failures: 0, median_duration_ms: null },
};

test("the list shows each Harness's roles, tools, Endpoints and how its calls went", async () => {
  fakeApi({ "GET /harnesses": [200, [WEATHER, JSON_ENFORCER]] });
  renderApp("/harnesses");

  const row = (await screen.findByRole("link", { name: "weather" })).closest("tr") as HTMLElement;
  const cells = within(row)
    .getAllByRole("cell")
    .map((cell) => cell.textContent);
  expect(cells).toEqual([
    "weatherSays the weather.",
    "toolscheck",
    "weather",
    "chat",
    "4",
    "75%",
    "120 ms",
  ]);
  const builtIn = screen.getByRole("link", { name: "json-enforcer" }).closest("tr") as HTMLElement;
  expect(within(builtIn).getByText("built-in")).toBeInTheDocument();
  expect(within(builtIn).getByText("prepare")).toHaveClass("role-prepare");
  expect(within(builtIn).getByText("check")).toHaveClass("role-check");
});

test("a new Harness starts from the empty template, and one that doesn't load says why", async () => {
  const user = userEvent.setup();
  const calls = fakeApi({
    "GET /harnesses": [200, []],
    "GET /harnesses/template": [200, "from harness import tool\n"],
    "POST /harnesses": [422, { detail: "ModuleNotFoundError: No module named 'x'" }],
  });
  renderApp("/harnesses");

  await user.click(await screen.findByRole("button", { name: /New Harness/ }));
  await user.type(screen.getByRole("textbox", { name: "Name" }), "fresh");
  await user.click(screen.getByRole("button", { name: /Create/ }));

  expect(await screen.findByText("ModuleNotFoundError: No module named 'x'")).toBeInTheDocument();
  const posted = calls.find((call) => call.route === "POST /harnesses");
  expect(posted?.body).toEqual({
    name: "fresh",
    description: "",
    code: "from harness import tool\n",
  });
});

test("the guide for an LLM is copied to the clipboard", async () => {
  const user = userEvent.setup();
  fakeApi({ "GET /harnesses": [200, []], "GET /harnesses/guide": [200, "# Writing a Harness"] });
  renderApp("/harnesses");

  await user.click(await screen.findByRole("button", { name: /Copy guide for your LLM/ }));

  await waitFor(async () =>
    expect(await navigator.clipboard.readText()).toBe("# Writing a Harness"),
  );
});

const harnessRoutes: Parameters<typeof fakeApi>[0] = {
  "GET /harnesses/weather": [200, WEATHER],
  "GET /harnesses/weather/failed-calls": [
    200,
    [
      {
        id: 1,
        time: "2026-11-23T10:00:00+00:00",
        endpoint: "chat",
        trace_id: "tr-7",
        role: "tool",
        function: "weather",
        duration_ms: 20,
        error: "KeyError: 'city'",
        output: "looking up\n",
      },
    ],
  ],
};

test("a Harness page shows its code, what the model sees and its failed calls", async () => {
  fakeApi({ ...harnessRoutes });
  renderApp("/harnesses/weather");

  expect(await screen.findByText("KeyError: 'city'")).toBeInTheDocument();
  expect(screen.getByText("looking up")).toBeInTheDocument();
  // The Endpoint using it, and the request a call failed in.
  const links = screen
    .getAllByRole("link", { name: "chat" })
    .map((link) => link.getAttribute("href"));
  expect(links).toEqual(["/serving/chat", "/serving/chat?trace=tr-7"]);
  expect(screen.getByRole("heading", { name: "What the model sees" })).toBeInTheDocument();
  expect(screen.getByText(/"city": \{/)).toBeInTheDocument();
  expect(screen.getByText("def")).toHaveClass("py-keyword");
  // Chat still uses it.
  expect(screen.getByRole("button", { name: /Delete/ })).toBeDisabled();
});

test("a save the Runner refuses shows the Python error in place", async () => {
  const user = userEvent.setup();
  const calls = fakeApi({
    ...harnessRoutes,
    "PUT /harnesses/weather": [422, { detail: "SyntaxError: invalid syntax" }],
  });
  renderApp("/harnesses/weather");

  await user.click(await screen.findByRole("button", { name: /Edit/ }));
  await user.selectOptions(screen.getByRole("combobox", { name: "Check mode" }), "stream");
  await user.type(screen.getByRole("textbox", { name: "Secret name" }), "NEW_TOKEN");
  await user.type(screen.getByLabelText("Secret value"), "s3cret");
  await user.click(screen.getByRole("button", { name: /Remove/ }));
  await user.click(screen.getByRole("button", { name: /Save/ }));

  expect(await screen.findByRole("alert")).toHaveTextContent("SyntaxError: invalid syntax");
  const saved = calls.find((call) => call.route === "PUT /harnesses/weather")?.body;
  expect(saved.check_mode).toBe("stream");
  expect(saved.secrets).toEqual({ API_TOKEN: null, NEW_TOKEN: "s3cret" });
  expect(screen.getByRole("spinbutton", { name: "Window size (characters)" })).toBeInTheDocument();
});
