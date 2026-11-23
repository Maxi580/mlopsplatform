import type { ReactNode } from "react";

// Comments, strings, decorators, keywords and numbers, in the order they are matched.
const TOKENS =
  /(#[^\n]*)|("""[\s\S]*?"""|'''[\s\S]*?'''|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')|(@\w+)|\b(and|as|assert|async|await|break|class|continue|def|del|elif|else|except|finally|for|from|global|if|import|in|is|lambda|None|nonlocal|not|or|pass|raise|return|True|False|try|while|with|yield)\b|\b(\d+(?:\.\d+)?)\b/g;
const KINDS = ["comment", "string", "decorator", "keyword", "number"];

/** Python source with its comments, strings, decorators, keywords and numbers coloured. */
export function highlighted(code: string): ReactNode[] {
  const parts: ReactNode[] = [];
  let at = 0;
  for (const match of code.matchAll(TOKENS)) {
    const index = match.index ?? 0;
    if (index > at) parts.push(code.slice(at, index));
    const kind = KINDS[match.slice(1).findIndex((group) => group !== undefined)];
    parts.push(
      <span key={index} className={`py-${kind}`}>
        {match[0]}
      </span>,
    );
    at = index + match[0].length;
  }
  parts.push(code.slice(at));
  return parts;
}

export function CodeView({ code }: { code: string }) {
  return (
    <pre className="code-view">
      <code>{highlighted(code)}</code>
    </pre>
  );
}

/** A textarea over the same text highlighted, so it edits like plain text and reads as code. */
export function CodeEditor({
  code,
  label,
  onChange,
}: {
  code: string;
  label: string;
  onChange: (code: string) => void;
}) {
  return (
    <div className="code-editor">
      <pre aria-hidden="true">
        {/* A trailing newline needs a line of its own to show. */}
        <code>{highlighted(`${code}\n`)}</code>
      </pre>
      <textarea
        aria-label={label}
        value={code}
        spellCheck={false}
        onChange={(event) => onChange(event.target.value)}
        onKeyDown={(event) => {
          // Tab indents, as in an editor, instead of leaving the field.
          if (event.key !== "Tab") return;
          event.preventDefault();
          const field = event.currentTarget;
          const { selectionStart, selectionEnd } = field;
          onChange(`${code.slice(0, selectionStart)}    ${code.slice(selectionEnd)}`);
          // React puts the cursor at the end of the new value; it belongs after the indent.
          requestAnimationFrame(() =>
            field.setSelectionRange(selectionStart + 4, selectionStart + 4),
          );
        }}
      />
    </div>
  );
}
