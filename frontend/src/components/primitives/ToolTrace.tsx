import { useState } from "react";

export interface AgentToolCall {
  step: number;
  tool: string;
  args: Record<string, unknown>;
  latency_sec: number;
  output_chars: number;
}

/** Compact expandable agent tool-call rows (adapted from Beautiful UI ToolChips). */
export function ToolTrace({ toolCalls }: { toolCalls: AgentToolCall[] }) {
  const [open, setOpen] = useState(false);
  const [openRows, setOpenRows] = useState<Set<number>>(new Set());

  if (!toolCalls.length) return null;

  const toggleRow = (idx: number) => {
    setOpenRows((prev) => {
      const next = new Set(prev);
      if (next.has(idx)) next.delete(idx);
      else next.add(idx);
      return next;
    });
  };

  return (
    <div className="w-full">
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setOpen((cur) => !cur)}
        className="-mx-1.5 flex w-fit items-center gap-1.5 rounded-control px-1.5 py-1 text-[12.5px] text-ink-2 transition-colors duration-100 hover:bg-hover"
      >
        <svg
          width="12"
          height="12"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="2.2"
          strokeLinecap="round"
          strokeLinejoin="round"
          className="transition-transform duration-200"
          style={{ transform: open ? "rotate(0deg)" : "rotate(-90deg)" }}
        >
          <path d="M6 9l6 6 6-6" />
        </svg>
        <span className="tabular-nums">
          {toolCalls.length} agent tool call{toolCalls.length === 1 ? "" : "s"}
        </span>
      </button>

      <div
        className="grid transition-[grid-template-rows,opacity] duration-300"
        style={{ gridTemplateRows: open ? "1fr" : "0fr", opacity: open ? 1 : 0 }}
      >
        <div className="overflow-hidden">
          <div className="mt-1.5 flex flex-col gap-1">
            {toolCalls.map((tc, idx) => {
              const rowOpen = openRows.has(idx);
              const argPreview = Object.entries(tc.args || {})
                .map(([k, v]) => `${k}=${JSON.stringify(v)}`)
                .join(", ");
              return (
                <div
                  key={`${tc.step}-${tc.tool}-${idx}`}
                  style={{ animation: "fade-up 240ms cubic-bezier(0.23,1,0.32,1) both" }}
                >
                  <button
                    type="button"
                    aria-expanded={rowOpen}
                    onClick={() => toggleRow(idx)}
                    className="group/row flex h-7 w-full min-w-0 items-center gap-2 rounded-control px-1.5 text-left transition-colors duration-100 hover:bg-hover"
                  >
                    <span className="relative flex size-4 shrink-0 items-center justify-center text-ink-3">
                      <svg
                        width="12"
                        height="12"
                        viewBox="0 0 24 24"
                        fill="none"
                        stroke="currentColor"
                        strokeWidth="2"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        className={`transition-opacity duration-100 group-hover/row:opacity-0 ${rowOpen ? "opacity-0" : ""}`}
                      >
                        <path d="M4 17l6-5-6-5M12 19h8" />
                      </svg>
                      <svg
                        width="12"
                        height="12"
                        viewBox="0 0 24 24"
                        fill="none"
                        stroke="currentColor"
                        strokeWidth="2.2"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        className={`absolute transition-[opacity,transform] duration-150 group-hover/row:opacity-100 ${rowOpen ? "opacity-100" : "opacity-0"}`}
                        style={{ transform: rowOpen ? "rotate(0deg)" : "rotate(-90deg)" }}
                      >
                        <path d="M6 9l6 6 6-6" />
                      </svg>
                    </span>

                    <span className="shrink-0 text-[12px] font-medium text-ink">
                      Step {tc.step} · {tc.tool}
                    </span>

                    <span className="inline-flex h-5.5 min-w-0 flex-1 items-center truncate rounded-chip bg-field px-1.5 font-mono text-[11px] text-ink-2 shadow-hairline">
                      {argPreview || "()"}
                    </span>

                    <span className="shrink-0 font-mono text-[11px] text-ink-3 tabular-nums">
                      {tc.latency_sec}s
                    </span>
                  </button>

                  <div
                    className="grid transition-[grid-template-rows,opacity] duration-250"
                    style={{
                      gridTemplateRows: rowOpen ? "1fr" : "0fr",
                      opacity: rowOpen ? 1 : 0,
                    }}
                  >
                    <div className="min-h-0 overflow-hidden">
                      <div className="mt-0.5 mb-1 ml-2.5 flex flex-col gap-0.5 border-l border-line-strong py-0.5 pl-3 font-mono text-[11px] text-ink-2">
                        <span>args: {JSON.stringify(tc.args || {})}</span>
                        <span className="text-green">
                          returned {tc.output_chars.toLocaleString()} chars in {tc.latency_sec}s
                        </span>
                      </div>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
}
