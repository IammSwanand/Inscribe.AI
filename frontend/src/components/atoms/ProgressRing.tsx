/** Small progress ring with content in the center (from Beautiful UI). */
export function ProgressRing({
  progress,
  tone = "accent",
  children,
  size = 30,
}: {
  progress: number;
  tone?: "orange" | "green" | "red" | "accent";
  children?: React.ReactNode;
  size?: number;
}) {
  const stroke = 2.5;
  const r = (size - stroke) / 2;
  const c = 2 * Math.PI * r;
  const tones = {
    orange: "var(--orange)",
    green: "var(--green)",
    red: "var(--red)",
    accent: "var(--accent)",
  };
  return (
    <span
      className="relative inline-flex shrink-0 items-center justify-center"
      style={{ width: size, height: size }}
    >
      <svg width={size} height={size} className="absolute inset-0 -rotate-90">
        <circle
          cx={size / 2}
          cy={size / 2}
          r={r}
          fill="none"
          stroke="var(--line-strong)"
          strokeWidth={stroke}
        />
        <circle
          cx={size / 2}
          cy={size / 2}
          r={r}
          fill="none"
          stroke={tones[tone]}
          strokeWidth={stroke}
          strokeLinecap="round"
          strokeDasharray={c}
          strokeDashoffset={c * (1 - Math.min(1, Math.max(0, progress)))}
          style={{ transition: "stroke-dashoffset 350ms cubic-bezier(0.23,1,0.32,1)" }}
        />
      </svg>
      <span className="relative text-[10px] font-semibold tabular-nums text-ink">
        {children}
      </span>
    </span>
  );
}
