/** Segmented control — equal-width segments, sliding thumb (from Beautiful UI). */
export function SegmentedControl<T extends string>({
  options,
  labels,
  value,
  onChange,
  className = "",
}: {
  options: readonly T[];
  labels?: Record<T, string>;
  value: T;
  onChange: (v: T) => void;
  className?: string;
}) {
  const index = Math.max(0, options.indexOf(value));
  return (
    <div
      className={`relative inline-grid h-8 select-none rounded-full bg-page p-0.5 shadow-hairline ${className}`}
      style={{ gridTemplateColumns: `repeat(${options.length}, 1fr)` }}
      role="tablist"
    >
      <span
        aria-hidden
        className="absolute inset-y-0.5 rounded-full bg-field shadow-hairline transition-transform duration-200"
        style={{
          width: `calc((100% - 4px) / ${options.length})`,
          left: 2,
          transform: `translateX(${index * 100}%)`,
          transitionTimingFunction: "cubic-bezier(0.23, 1, 0.32, 1)",
        }}
      />
      {options.map((opt) => (
        <button
          key={opt}
          type="button"
          role="tab"
          aria-selected={opt === value}
          onClick={() => onChange(opt)}
          className={`relative z-10 rounded-full px-3 text-[12.5px] font-medium whitespace-nowrap transition-colors duration-150 ${
            opt === value ? "text-ink" : "text-ink-3 hover:text-ink-2"
          }`}
        >
          {labels ? labels[opt] : opt}
        </button>
      ))}
    </div>
  );
}
