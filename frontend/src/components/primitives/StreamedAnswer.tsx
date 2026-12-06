import type { ReactNode } from "react";

interface StreamedAnswerProps {
  text: string;
  streaming: boolean;
  onInspectPage: (sourceFile: string, page: number) => void;
}

function renderInlineNodes(
  line: string,
  onInspectPage: (sourceFile: string, page: number) => void,
  isTailLine: boolean,
  streaming: boolean,
): ReactNode[] {
  // Split inline code, bold, and [source_file, page X] citations safely via React nodes (no HTML injection)
  const tokenRegex = /(\[[^\]\n,]+?,\s*page\s*\d+\]|`[^`]+`|\*\*[^*]+\*\*)/gi;
  const parts = line.split(tokenRegex);

  return parts.map((part, idx) => {
    const isLast = isTailLine && streaming && idx === parts.length - 1;
    const citeMatch = part.match(/^\[([^\]\n,]+?),\s*page\s*(\d+)\]$/i);
    if (citeMatch) {
      const file = citeMatch[1].trim();
      const page = Number(citeMatch[2]);
      return (
        <button
          key={idx}
          type="button"
          onClick={() => onInspectPage(file, page)}
          style={{ animation: "pop-in 220ms cubic-bezier(0.23,1,0.32,1) both" }}
          className="mx-0.5 inline-flex h-5 translate-y-[-1px] items-center gap-1 rounded-[5px] bg-accent-tint px-1.5 align-middle font-mono text-[11px] font-medium text-accent-ink shadow-hairline transition-colors hover:bg-accent/25 hover:text-white"
        >
          <span>{file}</span>
          <span className="opacity-75">p.{page}</span>
        </button>
      );
    }

    if (part.startsWith("`") && part.endsWith("`") && part.length >= 2) {
      return (
        <code
          key={idx}
          className="rounded-md bg-inset px-1.5 py-0.5 font-mono text-[12.5px] text-accent-ink"
        >
          {part.slice(1, -1)}
        </code>
      );
    }

    if (part.startsWith("**") && part.endsWith("**") && part.length >= 4) {
      return (
        <strong key={idx} className="font-semibold text-white">
          {part.slice(2, -2)}
        </strong>
      );
    }

    if (isLast && part.length > 0) {
      const cut = Math.max(0, part.length - 10);
      return (
        <span key={idx}>
          {part.slice(0, cut)}
          <span className="stream-tail">{part.slice(cut)}</span>
        </span>
      );
    }

    return <span key={idx}>{part}</span>;
  });
}

/** Markdown-formatted SSE streaming response with Beautiful UI blur tail, caret & clickable citation chips. */
export function StreamedAnswer({ text, streaming, onInspectPage }: StreamedAnswerProps) {
  if (!text) {
    return (
      <p className="text-[13.5px] text-ink-3">
        {streaming ? (
          <>
            Analyzing documents
            <span aria-hidden className="stream-caret is-streaming" />
          </>
        ) : null}
      </p>
    );
  }

  const lines = text.split(/\r?\n/);
  const blocks: ReactNode[] = [];
  let listItems: string[] = [];

  const flushList = (keyPrefix: string, isEndOfText: boolean) => {
    if (!listItems.length) return;
    const captured = listItems;
    listItems = [];
    blocks.push(
      <ul key={keyPrefix} className="my-2 ml-5 list-disc space-y-1 text-[14.5px] leading-relaxed text-ink">
        {captured.map((item, i) => {
          const isLast = isEndOfText && i === captured.length - 1;
          return (
            <li key={i}>
              {renderInlineNodes(item, onInspectPage, isLast, streaming)}
              {isLast && streaming && <span aria-hidden className="stream-caret is-streaming" />}
            </li>
          );
        })}
      </ul>,
    );
  };

  lines.forEach((rawLine, idx) => {
    const trimmed = rawLine.trim();
    const isLastLine = idx === lines.length - 1;

    if (!trimmed) {
      flushList(`ul-${idx}`, isLastLine);
      return;
    }

    const heading = trimmed.match(/^(#{1,4})\s+(.+)$/);
    if (heading) {
      flushList(`ul-${idx}`, false);
      blocks.push(
        <h3 key={`h-${idx}`} className="mt-3 mb-1.5 text-[15.5px] font-semibold text-white">
          {renderInlineNodes(heading[2], onInspectPage, isLastLine, streaming)}
          {isLastLine && streaming && <span aria-hidden className="stream-caret is-streaming" />}
        </h3>,
      );
      return;
    }

    const li = trimmed.match(/^(?:[-*]|\d+\.)\s+(.+)$/);
    if (li) {
      listItems.push(li[1]);
      if (isLastLine) flushList(`ul-end-${idx}`, true);
      return;
    }

    flushList(`ul-${idx}`, false);
    blocks.push(
      <p key={`p-${idx}`} className="my-1.5 text-[14.5px] leading-[1.7] text-ink">
        {renderInlineNodes(trimmed, onInspectPage, isLastLine, streaming)}
        {isLastLine && streaming && <span aria-hidden className="stream-caret is-streaming" />}
      </p>,
    );
  });

  return <div className="space-y-0.5">{blocks}</div>;
}
