import type { AgentToolCall } from "@/components/primitives/ToolTrace";
import type { RetrievedPassage } from "@/components/primitives/LegalContextCards";

export type QueryMode = "auto" | "fixed" | "agentic";

export interface HealthInfo {
  status: string;
  chroma_ok: boolean;
  indexed_chunks: number;
  groq_configured: boolean;
  default_model: string;
  chunking_strategy: string;
}

export interface IndexedDocument {
  source_file: string;
  matter_id: string;
  page_count: number;
  pages: number[];
  chunk_count: number;
}

export interface IngestionTaskStatus {
  task_id: string;
  matter_id: string;
  status: "queued" | "processing" | "completed" | "failed";
  stage: string;
  progress_pct: number;
  message: string;
  files: string[];
  files_total: number;
  files_completed: number;
  error: string | null;
}

export interface SourceRef {
  source: string;
  page: number;
}

export interface CitationValidation {
  valid_citations?: SourceRef[];
  unverified_citations?: SourceRef[];
  all_verified?: boolean;
}

export interface QueryMetrics {
  retrieval_sec?: number;
  generation_sec?: number;
  total_sec?: number;
  input_tokens?: number;
  output_tokens?: number;
  total_tokens?: number;
  estimated_cost_usd?: number;
}

export interface TelemetrySummary {
  count: number;
  avg_steps?: number;
  avg_total_sec?: number;
  p95_total_sec?: number;
  avg_tokens_per_query?: number;
  avg_tokens_per_sec?: number;
  avg_cost_usd?: number;
  total_cost_usd?: number;
}

export function getApiHeaders(apiKey: string, extra: Record<string, string> = {}) {
  const headers: Record<string, string> = { ...extra };
  if (apiKey.trim()) {
    headers["X-API-Key"] = apiKey.trim();
  }
  return headers;
}

export async function fetchHealth(): Promise<HealthInfo> {
  const resp = await fetch("/api/v1/health");
  if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
  return resp.json();
}

export async function fetchMatters(apiKey: string): Promise<string[]> {
  const resp = await fetch("/api/v1/matters", { headers: getApiHeaders(apiKey) });
  if (resp.status === 401) throw new Error("UNAUTHORIZED");
  if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
  const data = await resp.json();
  return data.matters || ["default"];
}

export async function fetchDocuments(apiKey: string, matterId: string): Promise<IndexedDocument[]> {
  const params = new URLSearchParams({ matter_id: matterId });
  const resp = await fetch(`/api/v1/documents?${params}`, { headers: getApiHeaders(apiKey) });
  if (resp.status === 401) throw new Error("UNAUTHORIZED");
  if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
  const data = await resp.json();
  return data.documents || [];
}

export async function fetchDocumentPage(
  apiKey: string,
  matterId: string,
  sourceFile: string,
  page: number,
): Promise<{ source_file: string; page: number; found: boolean; text: string }> {
  const params = new URLSearchParams({
    source_file: sourceFile,
    page: String(page),
    matter_id: matterId,
  });
  const resp = await fetch(`/api/v1/documents/page?${params}`, { headers: getApiHeaders(apiKey) });
  const body = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error(body.detail || `Page ${page} not found (HTTP ${resp.status})`);
  }
  return body;
}

export async function uploadDocumentsAsync(
  apiKey: string,
  matterId: string,
  files: File[],
  uploader: string,
  strategy: string,
): Promise<{ task_id: string }> {
  const fd = new FormData();
  fd.append("matter_id", matterId);
  fd.append("uploader", uploader || "web_user");
  fd.append("strategy", strategy);
  files.forEach((f) => fd.append("files", f));

  const resp = await fetch("/api/v1/documents", {
    method: "POST",
    headers: getApiHeaders(apiKey),
    body: fd,
  });
  const body = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    const detail = Array.isArray(body.detail)
      ? body.detail.map((d: { msg?: string }) => d.msg || JSON.stringify(d)).join("; ")
      : body.detail;
    throw new Error(detail || `Upload failed (HTTP ${resp.status})`);
  }
  return body;
}

export async function fetchTaskStatus(apiKey: string, taskId: string): Promise<IngestionTaskStatus> {
  const resp = await fetch(`/api/v1/tasks/${encodeURIComponent(taskId)}`, {
    headers: getApiHeaders(apiKey),
  });
  if (!resp.ok) throw new Error(`Task lookup failed (HTTP ${resp.status})`);
  return resp.json();
}

export async function deleteDocuments(apiKey: string, matterId: string, sourceFile?: string) {
  const params = new URLSearchParams({ matter_id: matterId });
  if (sourceFile) params.set("source_file", sourceFile);
  const resp = await fetch(`/api/v1/documents?${params}`, {
    method: "DELETE",
    headers: getApiHeaders(apiKey),
  });
  if (!resp.ok) throw new Error(`Delete failed (HTTP ${resp.status})`);
  return resp.json();
}

export async function fetchMetrics(apiKey: string): Promise<TelemetrySummary> {
  const resp = await fetch("/api/v1/metrics", { headers: getApiHeaders(apiKey) });
  if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
  return resp.json();
}

export interface StreamEventHandlers {
  onRoute?: (payload: { mode: string; reason: string }) => void;
  onStatus?: (payload: { stage?: string; message?: string }) => void;
  onAgentStep?: (payload: AgentToolCall) => void;
  onSources?: (payload: { sources: SourceRef[] }) => void;
  onToken?: (payload: { token: string }) => void;
  onMetadata?: (payload: {
    result?: string;
    sources?: SourceRef[];
    retrieved_passages?: RetrievedPassage[];
    citation_validation?: CitationValidation;
    metrics?: QueryMetrics;
    route_reason?: string;
    agent_trace?: { steps: number; stop_reason: string; tool_calls: AgentToolCall[] };
  }) => void;
  onError?: (payload: { detail: string }) => void;
}

export async function streamQuery(
  apiKey: string,
  matterId: string,
  query: string,
  mode: QueryMode,
  handlers: StreamEventHandlers,
) {
  const resp = await fetch("/api/v1/query/stream", {
    method: "POST",
    headers: getApiHeaders(apiKey, { "Content-Type": "application/json" }),
    body: JSON.stringify({ query, matter_id: matterId, mode }),
  });

  if (resp.status === 401) throw new Error("UNAUTHORIZED");
  if (!resp.ok) {
    const err = await resp.json().catch(() => ({}));
    throw new Error(err.detail || `Request failed (HTTP ${resp.status})`);
  }
  if (!resp.body) throw new Error("Empty streaming response body.");

  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const blocks = buffer.split(/\r?\n\r?\n/);
    buffer = blocks.pop() || "";

    for (const block of blocks) {
      if (!block.trim()) continue;
      let eventName = "message";
      const dataLines: string[] = [];
      for (const line of block.split(/\r?\n/)) {
        if (line.startsWith("event:")) eventName = line.slice(6).trim();
        else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
      }
      if (!dataLines.length) continue;
      try {
        const parsed = JSON.parse(dataLines.join("\n"));
        if (eventName === "route") handlers.onRoute?.(parsed);
        else if (eventName === "status") handlers.onStatus?.(parsed);
        else if (eventName === "agent_step") handlers.onAgentStep?.(parsed);
        else if (eventName === "sources") handlers.onSources?.(parsed);
        else if (eventName === "token") handlers.onToken?.(parsed);
        else if (eventName === "metadata") handlers.onMetadata?.(parsed);
        else if (eventName === "error") handlers.onError?.(parsed);
      } catch {
        /* ignore incomplete SSE event frame */
      }
    }
  }
}
