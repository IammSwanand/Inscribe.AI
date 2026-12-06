import { useLayoutEffect, useRef, useState } from "react";
import { Shimmer } from "@/components/atoms/Shimmer";

export interface TraceStep {
  id: string;
  label: string;
  detail?: string;
  done: boolean;
}

/** Expandable live reasoning/retrieval trace (adapted from Beautiful UI ThinkingState). */
export function ThinkingTrace({
  steps,
  working,
  summaryLabel,
}: {
  steps: TraceStep[];
  working: boolean;
  summaryLabel: string;
}) {
  const [manualExpanded, setManualExpanded] = useState<boolean | null>(null);
  const expanded = manualExpanded ?? working;
  const traceRef = useRef<HTMLDivElement>(null);
  const [lineHeight, setLineHeight] = useState(0);

  useLayoutEffect(() => {
    if (traceRef.current) setLineHeight(traceRef.current.offsetHeight);
  }, [steps.length, expanded, working]);

  if (!steps.length && !working) return null;

  return (
    <div className="flex w-full flex-col">
      <button
        type="button"
        aria-expanded={expanded}
        onClick={() => setManualExpanded((cur) => !(cur ?? working))}
        className="-mx-1.5 flex w-fit items-center gap-2 rounded-control px-1.5 py-1 transition-colors duration-100 hover:bg-hover"
      >
        <svg
          width="15"
          height="15"
          viewBox="0 0 24 24"
          className={working ? "text-accent-ink" : "text-ink-3"}
          fill="currentColor"
        >
          <path d="M12 2l2.4 7.2L22 12l-7.6 2.8L12 22l-2.4-7.2L2 12l7.6-2.8z" />
        </svg>

        {working ? (
          <Shimmer className="text-[13px] font-medium whitespace-nowrap">
            {summaryLabel}
          </Shimmer>
        ) : (
          <span
            className="text-[13px] font-medium whitespace-nowrap text-ink-2"
            style={{ animation: "fade-in 300ms ease-out both" }}
          >
            {summaryLabel}
          </span>
        )}

        <svg
          width="14"
          height="14"
          viewBox="0 0 24 24"
          fill="none"
          stroke="var(--ink-3)"
          strokeWidth="2.2"
          strokeLinecap="round"
          strokeLinejoin="round"
          className="transition-transform duration-300"
          style={{ transform: expanded ? "rotate(180deg)" : "rotate(0deg)" }}
        >
          <path d="M6 9l6 6 6-6" />
        </svg>
      </button>

      <div
        className="grid transition-[grid-template-rows,opacity] duration-300"
        style={{
          gridTemplateRows: expanded ? "1fr" : "0fr",
          opacity: expanded ? 1 : 0,
          transitionTimingFunction: "cubic-bezier(0.23, 1, 0.32, 1)",
        }}
      >
        <div className="overflow-hidden">
          <div className="relative mt-1 ml-[5px] pl-4">
            <span
              aria-hidden
              className="absolute left-[3px] w-px bg-line-strong"
              style={{
                top: -4,
                height: lineHeight ? Math.max(0, lineHeight - 6) : 0,
                transition: "height 400ms cubic-bezier(0.23,1,0.32,1)",
              }}
            />
            <div ref={traceRef} className="flex flex-col gap-1 py-1">
              {steps.map((row, idx) => (
                <div
                  key={row.id}
                  className="flex min-h-6 items-center gap-2 rounded-[6px] px-1.5 py-0.5 text-[12.5px]"
                  style={{ animation: `fade-up 260ms cubic-bezier(0.23,1,0.32,1) ${idx * 40}ms both` }}
                >
                  {row.done ? (
                    <svg
                      width="13"
                      height="13"
                      viewBox="0 0 24 24"
                      fill="none"
                      stroke="var(--green)"
                      strokeWidth="2.5"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      className="shrink-0"
                    >
                      <path d="M20 6L9 17l-5-5" />
                    </svg>
                  ) : (
                    <span
                      className="size-3 shrink-0 rounded-full border-[1.5px] border-line-strong border-t-accent-ink"
                      style={{ animation: "spin 700ms linear infinite" }}
                    />
                  )}
                  <span className="min-w-0 truncate font-medium text-ink">{row.label}</span>
                  {row.detail && (
                    <span className="truncate font-mono text-[11px] text-ink-3">{row.detail}</span>
                  )}
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
