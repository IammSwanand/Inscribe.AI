import { useState } from "react";

export interface RetrievedPassage {
  source_file: string;
  page: number;
  rerank_score?: number | null;
  rrf_score?: number | null;
  preview: string;
}

/** Retrieved legal evidence chunks (adapted from Beautiful UI ContextCards). */
export function LegalContextCards({
  passages,
  onInspectPage,
}: {
  passages: RetrievedPassage[];
  onInspectPage: (sourceFile: string, page: number) => void;
}) {
  const [open, setOpen] = useState(false);

  if (!passages.length) return null;

  return (
    <div className="w-full">
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setOpen((v) => !v)}
        className="-mx-1.5 flex w-fit items-center gap-2 rounded-control px-1.5 py-1 text-[12.5px] text-ink-2 transition-colors hover:bg-hover"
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
        <span className="font-medium text-ink-2">Retrieved Passages</span>
        <span className="inline-flex h-5 items-center rounded-md bg-inset px-1.5 text-[11px] font-medium text-ink-2 shadow-hairline tabular-nums">
          {passages.length}
        </span>
      </button>

      {open && (
        <div className="mt-2 grid gap-2 sm:grid-cols-2">
          {passages.map((p, idx) => (
            <div
              key={`${p.source_file}-${p.page}-${idx}`}
              className="overflow-hidden rounded-card bg-surface shadow-card"
              style={{
                animation: `fade-up 320ms cubic-bezier(0.23,1,0.32,1) ${idx * 60}ms both`,
              }}
            >
              <div className="primitive-card-bar flex items-center gap-2 border-b border-line">
                <span className="min-w-0 truncate text-[12px] font-medium text-ink">
                  {p.source_file}
                </span>
                <span className="ml-auto shrink-0 font-mono text-[11px] text-ink-3 tabular-nums">
                  p.{p.page}
                  {typeof p.rerank_score === "number" ? ` · ${p.rerank_score.toFixed(2)}` : ""}
                </span>
              </div>
              <p className="px-3 py-2 text-[12px] leading-relaxed text-ink-2 line-clamp-3">
                {p.preview}
              </p>
              <div className="px-3 pb-2.5">
                <button
                  type="button"
                  onClick={() => onInspectPage(p.source_file, p.page)}
                  className="inline-flex h-6 items-center gap-1.5 rounded-full bg-inset px-2.5 text-[11.5px] font-medium text-accent-ink shadow-btn transition-colors hover:bg-hover"
                >
                  <span className="flex size-3.5 items-center justify-center rounded-[4px] bg-accent text-[7px] font-bold text-white">
                    PG
                  </span>
                  Inspect Page {p.page}
                  <svg
                    width="9"
                    height="9"
                    viewBox="0 0 24 24"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="2.5"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  >
                    <path d="M7 17L17 7M7 7h10v10" />
                  </svg>
                </button>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
