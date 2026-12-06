import type { ReactNode } from "react";

export function Chip({
  children,
  tone = "neutral",
  className = "",
}: {
  children: ReactNode;
  tone?: "neutral" | "accent" | "orange";
  className?: string;
}) {
  const tones = {
    neutral: "bg-inset text-ink-2",
    accent: "bg-accent-tint text-accent-ink",
    orange: "bg-orange-tint text-orange",
  };
  return (
    <code
      className={`inline rounded-md px-1.5 py-0.5 font-mono text-[12px] leading-none align-[-1px] ${tones[tone]} ${className}`}
    >
      {children}
    </code>
  );
}

export function Monogram({
  children,
  color = "#4285f4",
  className = "",
}: {
  children: ReactNode;
  color?: string;
  className?: string;
}) {
  return (
    <span
      className={`flex size-4 shrink-0 items-center justify-center rounded-full text-[9px] font-semibold leading-none text-white ${className}`}
      style={{ background: color }}
    >
      {children}
    </span>
  );
}

export function EntityChip({
  name,
  color,
  monogram,
  onClick,
  className = "",
}: {
  name: string;
  color?: string;
  monogram?: ReactNode;
  onClick?: () => void;
  className?: string;
}) {
  const inner = (
    <>
      <Monogram color={color}>{monogram ?? name.charAt(0).toUpperCase()}</Monogram>
      <span className="text-[12px] font-medium text-ink">{name}</span>
    </>
  );

  if (onClick) {
    return (
      <button
        type="button"
        onClick={onClick}
        className={`mx-0.5 inline-flex items-center gap-1 rounded-full bg-field py-px pl-[3px] pr-2 align-middle shadow-hairline transition-colors hover:bg-hover-2 ${className}`}
      >
        {inner}
      </button>
    );
  }

  return (
    <span
      className={`mx-0.5 inline-flex items-center gap-1 rounded-full bg-field py-px pl-[3px] pr-2 align-middle shadow-hairline ${className}`}
    >
      {inner}
    </span>
  );
}
