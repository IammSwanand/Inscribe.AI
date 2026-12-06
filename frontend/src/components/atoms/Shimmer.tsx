/** Shimmering label — signals the agent is processing (from Beautiful UI). */
export function Shimmer({
  children,
  className = "",
}: {
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <span
      className={`inline-block bg-clip-text text-transparent ${className}`}
      style={{
        backgroundImage:
          "linear-gradient(90deg, var(--ink-3) 30%, var(--ink) 50%, var(--ink-3) 70%)",
        backgroundSize: "200% 100%",
        animation: "shimmer-text 1.6s linear infinite",
      }}
    >
      {children}
    </span>
  );
}
