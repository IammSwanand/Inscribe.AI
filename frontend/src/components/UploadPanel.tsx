import { useRef, useState } from "react";
import { CheckCircle2, FileText, UploadCloud, X } from "lucide-react";
import { ProgressRing } from "@/components/atoms/ProgressRing";
import { StatusPill } from "@/components/atoms/StatusPill";
import type { IngestionTaskStatus } from "@/lib/api";

interface UploadPanelProps {
  matterId: string;
  selectedFiles: File[];
  onFilesChange: (files: File[]) => void;
  uploader: string;
  onUploaderChange: (val: string) => void;
  strategy: string;
  onStrategyChange: (val: string) => void;
  consent: boolean;
  onConsentChange: (val: boolean) => void;
  uploadTask: IngestionTaskStatus | null;
  uploadError: string | null;
  onUpload: () => void;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

/** Shared encrypted document upload + async progress panel (used in center onboarding & Add Docs modal). */
export function UploadPanel({
  matterId,
  selectedFiles,
  onFilesChange,
  uploader,
  onUploaderChange,
  strategy,
  onStrategyChange,
  consent,
  onConsentChange,
  uploadTask,
  uploadError,
  onUpload,
}: UploadPanelProps) {
  const [dragOver, setDragOver] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const isUploading = uploadTask?.status === "queued" || uploadTask?.status === "processing";
  const hasFiles = selectedFiles.length > 0;

  const mergeFiles = (incoming: File[]) => {
    const map = new Map<string, File>();
    for (const f of selectedFiles) map.set(`${f.name}:${f.size}`, f);
    for (const f of incoming) map.set(`${f.name}:${f.size}`, f);
    onFilesChange(Array.from(map.values()));
  };

  const removeFile = (index: number) => {
    onFilesChange(selectedFiles.filter((_, i) => i !== index));
  };

  return (
    <div className="space-y-3 text-left">
      <label
        onDragOver={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragOver(false);
          if (e.dataTransfer.files?.length) mergeFiles(Array.from(e.dataTransfer.files));
        }}
        className={`flex cursor-pointer flex-col items-center justify-center rounded-card border border-dashed px-4 py-5 text-center transition-colors ${
          dragOver
            ? "border-accent bg-accent-tint"
            : hasFiles
              ? "border-green/50 bg-green-tint/30 hover:border-green"
              : "border-line-strong bg-canvas/70 hover:border-accent/60 hover:bg-hover/40"
        }`}
      >
        <input
          ref={fileInputRef}
          type="file"
          multiple
          accept=".pdf,.docx,.txt"
          className="hidden"
          onChange={(e) => {
            const picked = Array.from(e.target.files || []);
            if (picked.length) mergeFiles(picked);
            e.target.value = "";
          }}
        />
        {hasFiles ? (
          <>
            <CheckCircle2 className="mb-1.5 size-6 text-green" />
            <span className="text-[13.5px] font-medium text-white">
              {selectedFiles.length} document{selectedFiles.length === 1 ? "" : "s"} attached
            </span>
            <span className="mt-0.5 text-[11.5px] text-ink-2">
              Click or drop more PDF, DOCX, or TXT files to add
            </span>
          </>
        ) : (
          <>
            <UploadCloud className="mb-2 size-6 text-accent-ink" />
            <span className="text-[13.5px] font-medium text-ink">
              Drop PDF, DOCX, or TXT files here
            </span>
            <span className="mt-1 text-[12px] text-ink-3">
              Files will be encrypted and indexed into matter &ldquo;{matterId}&rdquo;
            </span>
          </>
        )}
      </label>

      {/* Visual list of attached files ready for ingestion */}
      {hasFiles && (
        <ul className="max-h-32 space-y-1.5 overflow-y-auto pr-0.5">
          {selectedFiles.map((file, idx) => (
            <li
              key={`${file.name}-${file.size}-${idx}`}
              className="flex items-center justify-between gap-2 rounded-control bg-canvas px-3 py-2 shadow-hairline"
              style={{ animation: "fade-up 200ms cubic-bezier(0.23,1,0.32,1) both" }}
            >
              <div className="flex min-w-0 items-center gap-2">
                <FileText className="size-4 shrink-0 text-accent-ink" />
                <div className="min-w-0">
                  <div className="truncate text-[12.5px] font-medium text-white">{file.name}</div>
                  <div className="text-[11px] text-ink-3 tabular-nums">{formatBytes(file.size)}</div>
                </div>
              </div>
              <div className="flex shrink-0 items-center gap-2">
                <StatusPill tone="green" className="h-5 px-2 text-[10.5px]">
                  Attached
                </StatusPill>
                {!isUploading && (
                  <button
                    type="button"
                    onClick={() => removeFile(idx)}
                    aria-label={`Remove ${file.name}`}
                    className="rounded-md p-1 text-ink-3 hover:bg-hover hover:text-ink"
                  >
                    <X className="size-3.5" />
                  </button>
                )}
              </div>
            </li>
          ))}
        </ul>
      )}

      <div className="grid gap-2.5 sm:grid-cols-2">
        <input
          value={uploader}
          onChange={(e) => onUploaderChange(e.target.value)}
          placeholder="Uploader name (optional)"
          className="w-full rounded-control border border-line bg-field px-3 py-2 text-[13px] text-ink outline-none focus:border-accent"
        />
        <select
          value={strategy}
          onChange={(e) => onStrategyChange(e.target.value)}
          aria-label="Chunking Strategy"
          className="w-full rounded-control border border-line bg-field px-3 py-2 text-[13px] text-ink outline-none focus:border-accent"
        >
          <option value="parent_child">Chunking: Parent-Child (Recommended)</option>
          <option value="section_aware">Chunking: Section-Aware</option>
          <option value="recursive">Chunking: Recursive (800/200)</option>
        </select>
      </div>

      <label className="flex items-start gap-2 text-[12px] leading-snug text-ink-2">
        <input
          type="checkbox"
          checked={consent}
          onChange={(e) => onConsentChange(e.target.checked)}
          className="mt-0.5 accent-accent"
        />
        <span>
          I consent to encrypted processing &amp; indexing into matter{" "}
          <strong className="text-ink">{matterId}</strong>.
        </span>
      </label>

      <button
        type="button"
        disabled={!hasFiles || !consent || isUploading}
        onClick={onUpload}
        className="gemini-gradient w-full rounded-full py-2.5 text-[13px] font-semibold text-white shadow-btn transition-opacity disabled:opacity-40"
      >
        {isUploading ? "Ingesting Documents..." : "Encrypt & Ingest Files"}
      </button>

      {hasFiles && !consent && !isUploading && (
        <p className="text-[11.5px] text-orange">
          Check the consent box above to enable encryption &amp; ingestion.
        </p>
      )}

      {(uploadTask || uploadError) && (
        <div className="flex items-center gap-3 rounded-card bg-canvas p-3 shadow-hairline">
          <ProgressRing
            progress={(uploadTask?.progress_pct || 0) / 100}
            tone={uploadError ? "red" : uploadTask?.status === "completed" ? "green" : "accent"}
            size={36}
          >
            {uploadTask?.progress_pct || 0}%
          </ProgressRing>
          <div className="min-w-0 flex-1">
            <div className="text-[11.5px] font-semibold text-ink uppercase">
              {uploadError ? "Failed" : uploadTask?.stage}
            </div>
            <div className="truncate text-[11.5px] text-ink-3">
              {uploadError || uploadTask?.message}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
