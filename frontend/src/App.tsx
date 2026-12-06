import { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  ArrowUp,
  ChevronLeft,
  ChevronRight,
  FilePlus2,
  FileText,
  FolderOpen,
  FolderPlus,
  KeyRound,
  Menu,
  MessageSquare,
  MessageSquarePlus,
  Sparkles,
  Trash2,
  X,
} from "lucide-react";
import { Button } from "@/components/atoms/Button";
import { SegmentedControl } from "@/components/atoms/SegmentedControl";
import { StatusPill } from "@/components/atoms/StatusPill";
import { EntityChip, Monogram } from "@/components/atoms/EntityChip";
import { UploadPanel } from "@/components/UploadPanel";
import { ThinkingTrace } from "@/components/primitives/ThinkingTrace";
import { ToolTrace } from "@/components/primitives/ToolTrace";
import { LegalContextCards } from "@/components/primitives/LegalContextCards";
import { StreamedAnswer } from "@/components/primitives/StreamedAnswer";
import {
  deleteDocuments,
  fetchDocumentPage,
  fetchDocuments,
  fetchHealth,
  fetchMatters,
  fetchMetrics,
  fetchTaskStatus,
  streamQuery,
  uploadDocumentsAsync,
  type HealthInfo,
  type IndexedDocument,
  type IngestionTaskStatus,
  type QueryMode,
  type TelemetrySummary,
} from "@/lib/api";
import {
  deriveChatTitle,
  loadMatterChats,
  saveMatterChats,
  type ChatSession,
  type ChatTurn,
} from "@/lib/chatStore";

const MODE_LABELS: Record<QueryMode, string> = {
  auto: "Auto Router",
  fixed: "Fixed Hybrid",
  agentic: "Agentic Loop",
};

type MatterTab = "chats" | "docs";

const STARTER_PROMPTS = [
  "Summarize the key obligations, payment terms, and governing law.",
  "Are there any indemnification caps, carve-outs, or liability exclusions?",
  "Compare termination rights and notice periods across all agreements.",
];

export default function App() {
  const [matterId, setMatterId] = useState("default");
  const [matters, setMatters] = useState<string[]>(["default"]);
  const [newMatterOpen, setNewMatterOpen] = useState(false);
  const [newMatterName, setNewMatterName] = useState("");
  const [matterTab, setMatterTab] = useState<MatterTab>("chats");

  const [docs, setDocs] = useState<IndexedDocument[]>([]);
  const [docsLoaded, setDocsLoaded] = useState(false);
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [apiKey, setApiKey] = useState(() => sessionStorage.getItem("inscribe_api_key") || "");

  // Chat sessions scoped per matter
  const [chats, setChats] = useState<ChatSession[]>(() => loadMatterChats("default"));
  const [activeChatId, setActiveChatId] = useState<string | null>(null);

  const [mode, setMode] = useState<QueryMode>("auto");
  const [queryInput, setQueryInput] = useState("");
  const [isStreaming, setIsStreaming] = useState(false);

  // Upload state
  const [selectedFiles, setSelectedFiles] = useState<File[]>([]);
  const [uploader, setUploader] = useState("");
  const [strategy, setStrategy] = useState("parent_child");
  const [consent, setConsent] = useState(false);
  const [uploadTask, setUploadTask] = useState<IngestionTaskStatus | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [uploadNotice, setUploadNotice] = useState<string | null>(null);
  const [uploadModalOpen, setUploadModalOpen] = useState(false);

  // Drawer & Modals
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [drawer, setDrawer] = useState<{
    open: boolean;
    sourceFile: string;
    page: number;
    text: string;
    loading: boolean;
  }>({ open: false, sourceFile: "", page: 1, text: "", loading: false });

  const [keyModalOpen, setKeyModalOpen] = useState(false);
  const [keyDraft, setKeyDraft] = useState(apiKey);
  const [metricsModal, setMetricsModal] = useState<{ open: boolean; data: TelemetrySummary | null }>({
    open: false,
    data: null,
  });

  const feedEndRef = useRef<HTMLDivElement>(null);
  const activeChat = chats.find((c) => c.id === activeChatId) || null;
  const activeTurns = activeChat?.turns || [];
  const showOnboardingUpload = docsLoaded && docs.length === 0 && activeTurns.length === 0;

  const refreshWorkspace = useCallback(
    async (targetMatter = matterId) => {
      try {
        const h = await fetchHealth();
        setHealth(h);
      } catch {
        setHealth(null);
      }
      try {
        const m = await fetchMatters(apiKey);
        const unique = Array.from(new Set([...m, targetMatter])).sort();
        setMatters(unique);
      } catch (err) {
        if ((err as Error).message === "UNAUTHORIZED") setKeyModalOpen(true);
      }
      try {
        const d = await fetchDocuments(apiKey, targetMatter);
        setDocs(d);
      } catch {
        setDocs([]);
      } finally {
        setDocsLoaded(true);
      }
    },
    [apiKey, matterId],
  );

  useEffect(() => {
    setDocsLoaded(false);
    setChats(loadMatterChats(matterId));
    setActiveChatId(null);
    setSelectedFiles([]);
    setUploadTask(null);
    setUploadError(null);
    refreshWorkspace(matterId);
  }, [matterId, refreshWorkspace]);

  useEffect(() => {
    feedEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [activeTurns.length, activeChatId]);

  const inspectPage = async (sourceFile: string, page: number) => {
    const safePage = Math.max(1, page || 1);
    setDrawer({ open: true, sourceFile, page: safePage, text: "", loading: true });
    try {
      const res = await fetchDocumentPage(apiKey, matterId, sourceFile, safePage);
      setDrawer({
        open: true,
        sourceFile: res.source_file || sourceFile,
        page: res.page || safePage,
        text: res.text || "[Empty Page]",
        loading: false,
      });
    } catch (err) {
      setDrawer({
        open: true,
        sourceFile,
        page: safePage,
        text: (err as Error).message,
        loading: false,
      });
    }
  };

  const handleCreateMatter = () => {
    const cleaned = newMatterName
      .trim()
      .replace(/[^a-zA-Z0-9_-]+/g, "_")
      .replace(/^_+|_+$/g, "");
    if (!cleaned) return;
    setNewMatterName("");
    setNewMatterOpen(false);
    setDrawer((d) => ({ ...d, open: false }));
    setMatters((prev) => Array.from(new Set([...prev, cleaned])).sort());
    setMatterId(cleaned);
  };

  const handleUpload = async () => {
    if (!selectedFiles.length || !consent) return;
    setUploadError(null);
    setUploadTask({
      task_id: "pending",
      matter_id: matterId,
      status: "queued",
      stage: "uploading",
      progress_pct: 5,
      message: "Uploading files to async ingestion queue...",
      files: selectedFiles.map((f) => f.name),
      files_total: selectedFiles.length,
      files_completed: 0,
      error: null,
    });

    try {
      const { task_id } = await uploadDocumentsAsync(apiKey, matterId, selectedFiles, uploader, strategy);
      while (true) {
        const status = await fetchTaskStatus(apiKey, task_id);
        setUploadTask(status);
        if (status.status === "completed") {
          const uploadedCount = selectedFiles.length;
          setSelectedFiles([]);
          await refreshWorkspace(matterId);
          setMatterTab("docs");
          setUploadModalOpen(false);
          setUploadTask(null);
          setUploadNotice(
            `Uploaded ${uploadedCount} document${uploadedCount === 1 ? "" : "s"} to "${matterId}" — ${status.message}`,
          );
          setTimeout(() => setUploadNotice(null), 7000);
          break;
        }
        if (status.status === "failed") {
          throw new Error(status.error || "Background ingestion failed.");
        }
        await new Promise((r) => setTimeout(r, 450));
      }
    } catch (err) {
      setUploadTask(null);
      setUploadError((err as Error).message);
    }
  };

  const handleDeleteDoc = async (sourceFile?: string) => {
    if (!sourceFile && !window.confirm(`Delete all documents in matter "${matterId}"?`)) return;
    await deleteDocuments(apiKey, matterId, sourceFile);
    if (!sourceFile) setDrawer((d) => ({ ...d, open: false }));
    await refreshWorkspace(matterId);
  };

  const handleDeleteChat = (chatId: string) => {
    const next = chats.filter((c) => c.id !== chatId);
    setChats(next);
    saveMatterChats(matterId, next);
    if (activeChatId === chatId) setActiveChatId(null);
  };

  const handleSubmit = async (promptText: string) => {
    const q = promptText.trim();
    if (!q || isStreaming) return;

    const targetMatter = matterId;
    const now = Date.now();
    const turnId = `${now}-${Math.random().toString(36).slice(2, 7)}`;
    const targetChatId = activeChatId || `chat-${now}-${Math.random().toString(36).slice(2, 6)}`;
    const isNewChat = !activeChatId;

    setQueryInput("");
    setIsStreaming(true);
    setMatterTab("chats");
    if (isNewChat) setActiveChatId(targetChatId);

    const newTurn: ChatTurn = {
      id: turnId,
      question: q,
      answer: "",
      streaming: true,
      traceSteps: [{ id: "init", label: "Routing query", detail: MODE_LABELS[mode], done: false }],
      toolCalls: [],
      sources: [],
      passages: [],
    };

    const mutateSessions = (
      updater: (list: ChatSession[]) => ChatSession[],
      persist = false,
    ) => {
      setChats((prev) => {
        const next = updater(prev);
        if (persist) saveMatterChats(targetMatter, next);
        return next;
      });
    };

    mutateSessions((prev) => {
      if (isNewChat) {
        const created: ChatSession = {
          id: targetChatId,
          matterId: targetMatter,
          title: deriveChatTitle(q),
          createdAt: now,
          updatedAt: now,
          turns: [newTurn],
        };
        return [created, ...prev];
      }
      return prev
        .map((c) =>
          c.id === targetChatId ? { ...c, updatedAt: now, turns: [...c.turns, newTurn] } : c,
        )
        .sort((a, b) => b.updatedAt - a.updatedAt);
    }, true);

    const updateTurn = (updater: (t: ChatTurn) => ChatTurn, persist = false) => {
      mutateSessions(
        (prev) =>
          prev.map((c) =>
            c.id === targetChatId
              ? {
                  ...c,
                  updatedAt: Date.now(),
                  turns: c.turns.map((t) => (t.id === turnId ? updater(t) : t)),
                }
              : c,
          ),
        persist,
      );
    };

    try {
      await streamQuery(apiKey, targetMatter, q, mode, {
        onRoute: (p) => {
          updateTurn((t) => ({
            ...t,
            routeReason: p.reason || p.mode,
            answer: p.reason === "escalated_low_confidence" ? "" : t.answer,
            traceSteps: [
              ...t.traceSteps.map((s) => ({ ...s, done: true })),
              { id: `route-${Date.now()}`, label: `Route: ${p.mode}`, detail: p.reason, done: true },
            ],
          }));
        },
        onStatus: (p) => {
          updateTurn((t) => ({
            ...t,
            traceSteps: [
              ...t.traceSteps.map((s) => ({ ...s, done: true })),
              {
                id: `st-${Date.now()}-${t.traceSteps.length}`,
                label: p.message || p.stage || "Working",
                done: false,
              },
            ],
          }));
        },
        onAgentStep: (tc) => {
          updateTurn((t) => ({
            ...t,
            toolCalls: [...t.toolCalls, tc],
            traceSteps: [
              ...t.traceSteps.map((s) => ({ ...s, done: true })),
              {
                id: `tc-${tc.step}-${tc.tool}-${t.toolCalls.length}`,
                label: `Tool: ${tc.tool}`,
                detail: `${tc.latency_sec}s`,
                done: true,
              },
            ],
          }));
        },
        onSources: (p) => {
          updateTurn((t) => ({ ...t, sources: p.sources || [] }));
        },
        onToken: (p) => {
          updateTurn((t) => ({
            ...t,
            answer: t.answer + (p.token || ""),
            traceSteps: t.traceSteps.map((s) => ({ ...s, done: true })),
          }));
        },
        onMetadata: (p) => {
          updateTurn(
            (t) => ({
              ...t,
              answer: p.result || t.answer,
              sources: p.sources || t.sources,
              passages: p.retrieved_passages || [],
              citationValidation: p.citation_validation,
              metrics: p.metrics,
              routeReason: p.route_reason || t.routeReason,
              toolCalls: p.agent_trace?.tool_calls || t.toolCalls,
              streaming: false,
              traceSteps: t.traceSteps.map((s) => ({ ...s, done: true })),
            }),
            true,
          );
        },
        onError: (p) => {
          updateTurn(
            (t) => ({
              ...t,
              streaming: false,
              error: p.detail || "Streaming error",
              traceSteps: t.traceSteps.map((s) => ({ ...s, done: true })),
            }),
            true,
          );
        },
      });
      updateTurn(
        (t) => ({
          ...t,
          streaming: false,
          traceSteps: t.traceSteps.map((s) => ({ ...s, done: true })),
        }),
        true,
      );
    } catch (err) {
      const msg = (err as Error).message;
      if (msg === "UNAUTHORIZED") setKeyModalOpen(true);
      updateTurn(
        (t) => ({
          ...t,
          streaming: false,
          error: msg,
          traceSteps: t.traceSteps.map((s) => ({ ...s, done: true })),
        }),
        true,
      );
    } finally {
      setIsStreaming(false);
    }
  };

  const llmPillTone = !health ? "red" : !health.groq_configured ? "orange" : "green";
  const llmPillLabel = !health
    ? "API Offline"
    : !health.groq_configured
      ? "GROQ_API_KEY missing"
      : `${health.default_model} · ${MODE_LABELS[mode]}`;

  return (
    <div className="flex h-screen overflow-hidden bg-canvas text-ink">
      {/* Left Sidebar: Option 1 — Matter Switcher + Active Matter Container (Chats | Docs) */}
      <aside
        className={`fixed inset-y-0 left-0 z-30 flex w-[304px] shrink-0 flex-col border-r border-line bg-page transition-transform duration-200 lg:static lg:translate-x-0 ${
          sidebarOpen ? "translate-x-0" : "-translate-x-full"
        }`}
      >
        {/* Brand */}
        <div className="flex items-center justify-between border-b border-line px-4 py-3.5">
          <div className="flex items-center gap-3">
            <div className="gemini-gradient flex size-9 items-center justify-center rounded-[10px] text-white shadow-raised">
              <Sparkles className="size-4.5" />
            </div>
            <div>
              <h1 className="text-[16px] font-semibold tracking-tight text-white">Inscribe.AI</h1>
              <p className="text-[11.5px] text-ink-3">Legal Research Workspace</p>
            </div>
          </div>
          <button
            type="button"
            onClick={() => setSidebarOpen(false)}
            className="rounded-control p-1 text-ink-3 hover:bg-hover hover:text-ink lg:hidden"
            aria-label="Close sidebar"
          >
            <X className="size-4" />
          </button>
        </div>

        {/* Matters (Compact Vertical List) */}
        <section className="border-b border-line px-3.5 py-3">
          <div className="mb-2 flex items-center justify-between px-1">
            <h2 className="text-[11px] font-semibold tracking-wider text-ink-3 uppercase">
              Matters ({matters.length})
            </h2>
            <button
              type="button"
              onClick={() => setNewMatterOpen((v) => !v)}
              className="inline-flex items-center gap-1 text-[11.5px] font-medium text-accent-ink hover:underline"
            >
              <FolderPlus className="size-3.5" />
              New
            </button>
          </div>

          <ul className="max-h-[140px] space-y-1 overflow-y-auto pr-0.5">
            {matters.map((m) => {
              const isSelected = m === matterId;
              const palette = ["#4285f4", "#9b72cb", "#10a37f", "#d96570", "#f59e0b"];
              const colorIdx = Array.from(m).reduce((acc, ch) => acc + ch.charCodeAt(0), 0) % palette.length;
              const matterChatsCount = isSelected ? chats.length : loadMatterChats(m).length;

              return (
                <li key={m}>
                  <button
                    type="button"
                    onClick={() => {
                      setDrawer((d) => ({ ...d, open: false }));
                      setNewMatterOpen(false);
                      setMatterId(m);
                    }}
                    className={`flex w-full items-center justify-between gap-2 rounded-control px-2 py-1.5 text-left transition-colors ${
                      isSelected
                        ? "bg-field text-white shadow-hairline"
                        : "text-ink-2 hover:bg-hover/60 hover:text-ink"
                    }`}
                  >
                    <span className="flex min-w-0 items-center gap-2">
                      <Monogram color={palette[colorIdx]}>{m.charAt(0).toUpperCase()}</Monogram>
                      <span className="truncate text-[12.5px] font-medium">{m}</span>
                    </span>
                    <span className="shrink-0 font-mono text-[10.5px] text-ink-3 tabular-nums">
                      {isSelected ? `${docs.length}d · ${matterChatsCount}c` : `${matterChatsCount}c`}
                    </span>
                  </button>
                </li>
              );
            })}
          </ul>

          {newMatterOpen && (
            <div className="mt-2.5 flex flex-col gap-2 px-0.5" style={{ animation: "fade-up 200ms ease both" }}>
              <input
                value={newMatterName}
                onChange={(e) => setNewMatterName(e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && handleCreateMatter()}
                placeholder="e.g. acme_vs_globex"
                maxLength={48}
                className="w-full rounded-control border border-line bg-inset px-2.5 py-1.5 text-[12.5px] text-ink outline-none focus:border-accent"
              />
              <div className="flex gap-1.5">
                <Button variant="accent" size="xs" onClick={handleCreateMatter}>
                  Create / Switch
                </Button>
                <Button variant="quiet" size="xs" onClick={() => setNewMatterOpen(false)}>
                  Cancel
                </Button>
              </div>
            </div>
          )}
        </section>

        {/* Active Matter Container: Selected Matter Name + Chats / Docs Segmented Tabs */}
        <div className="flex min-h-0 flex-1 flex-col px-3 py-3">
          <div className="flex min-h-0 flex-1 flex-col rounded-card bg-canvas/70 p-3 shadow-hairline">
            {/* Active Matter Header */}
            <div className="mb-2.5 flex items-center justify-between gap-2">
              <div className="flex min-w-0 items-center gap-2">
                <FolderOpen className="size-4 shrink-0 text-accent-ink" />
                <span className="truncate text-[13.5px] font-semibold text-white" title={matterId}>
                  {matterId}
                </span>
              </div>
              <span className="shrink-0 font-mono text-[10.5px] text-ink-3 tabular-nums">
                {chats.length}c · {docs.length}d
              </span>
            </div>

            {/* Chats | Docs Tab Switcher */}
            <SegmentedControl
              options={["chats", "docs"] as const}
              labels={{
                chats: `Chats (${chats.length})`,
                docs: `Docs (${docs.length})`,
              }}
              value={matterTab}
              onChange={setMatterTab}
              className="mb-3 w-full"
            />

            {/* Tab Body */}
            <div className="min-h-0 flex-1 overflow-y-auto pr-0.5">
              {matterTab === "chats" ? (
                <div className="space-y-2">
                  <button
                    type="button"
                    disabled={docs.length === 0}
                    onClick={() => {
                      setActiveChatId(null);
                      setSidebarOpen(false);
                    }}
                    className="flex w-full items-center justify-center gap-1.5 rounded-control bg-field px-3 py-2 text-[12.5px] font-medium text-ink shadow-hairline transition-colors hover:bg-hover disabled:opacity-40"
                  >
                    <MessageSquarePlus className="size-3.5 text-accent-ink" />
                    New Chat
                  </button>

                  {chats.length === 0 ? (
                    <p className="pt-2 text-center text-[12px] leading-relaxed text-ink-3">
                      {docs.length === 0
                        ? `Upload documents for "${matterId}" to start a chat.`
                        : `No chats yet in "${matterId}". Ask a question to begin.`}
                    </p>
                  ) : (
                    <ul className="space-y-1.5">
                      {chats.map((chat) => {
                        const isActive = chat.id === activeChatId;
                        return (
                          <li
                            key={chat.id}
                            className={`group flex items-center justify-between gap-1.5 rounded-control px-2.5 py-2 transition-colors ${
                              isActive
                                ? "bg-hover shadow-hairline"
                                : "bg-transparent hover:bg-hover/60"
                            }`}
                          >
                            <button
                              type="button"
                              onClick={() => {
                                setActiveChatId(chat.id);
                                setSidebarOpen(false);
                              }}
                              className="flex min-w-0 flex-1 items-center gap-2 text-left"
                            >
                              <MessageSquare
                                className={`size-3.5 shrink-0 ${
                                  isActive ? "text-accent-ink" : "text-ink-3"
                                }`}
                              />
                              <div className="min-w-0">
                                <div
                                  className={`truncate text-[12.5px] font-medium ${
                                    isActive ? "text-white" : "text-ink-2 group-hover:text-ink"
                                  }`}
                                >
                                  {chat.title}
                                </div>
                                <div className="text-[10.5px] text-ink-3 tabular-nums">
                                  {chat.turns.length} Q&amp;A
                                </div>
                              </div>
                            </button>
                            <button
                              type="button"
                              onClick={() => handleDeleteChat(chat.id)}
                              title="Delete chat"
                              className="rounded-md p-1 text-ink-3 opacity-0 transition-opacity group-hover:opacity-80 hover:bg-red-tint hover:text-red hover:opacity-100"
                            >
                              <Trash2 className="size-3.5" />
                            </button>
                          </li>
                        );
                      })}
                    </ul>
                  )}
                </div>
              ) : (
                <div className="space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <button
                      type="button"
                      onClick={() => {
                        setUploadError(null);
                        setUploadTask(null);
                        setUploadModalOpen(true);
                      }}
                      className="inline-flex flex-1 items-center justify-center gap-1.5 rounded-control bg-field px-2.5 py-1.5 text-[12px] font-medium text-ink shadow-hairline transition-colors hover:bg-hover"
                    >
                      <FilePlus2 className="size-3.5 text-accent-ink" />
                      Add Docs
                    </button>
                    {docs.length > 0 && (
                      <button
                        type="button"
                        onClick={() => handleDeleteDoc()}
                        className="rounded-control px-2.5 py-1.5 text-[11.5px] font-medium text-red transition-colors hover:bg-red-tint"
                      >
                        Clear
                      </button>
                    )}
                  </div>

                  {docs.length === 0 ? (
                    <p className="pt-2 text-center text-[12px] leading-relaxed text-ink-3">
                      No documents indexed in &ldquo;{matterId}&rdquo; yet.
                    </p>
                  ) : (
                    <ul className="space-y-1.5">
                      {docs.map((d) => (
                        <li
                          key={d.source_file}
                          className="group flex items-center justify-between gap-2 rounded-control bg-page/70 px-2.5 py-2 shadow-hairline transition-colors hover:bg-hover"
                        >
                          <button
                            type="button"
                            onClick={() => inspectPage(d.source_file, d.pages?.[0] || 1)}
                            className="flex min-w-0 flex-1 items-center gap-2 text-left"
                          >
                            <FileText className="size-3.5 shrink-0 text-accent-ink" />
                            <div className="min-w-0">
                              <div className="truncate text-[12.5px] font-medium text-ink group-hover:text-accent-ink">
                                {d.source_file}
                              </div>
                              <div className="text-[11px] text-ink-3 tabular-nums">
                                {d.page_count} page(s) · {d.chunk_count} chunks
                              </div>
                            </div>
                          </button>
                          <button
                            type="button"
                            onClick={() => handleDeleteDoc(d.source_file)}
                            title={`Delete ${d.source_file}`}
                            className="rounded-md p-1 text-ink-3 opacity-70 hover:bg-red-tint hover:text-red hover:opacity-100"
                          >
                            <Trash2 className="size-3.5" />
                          </button>
                        </li>
                      ))}
                    </ul>
                  )}
                </div>
              )}
            </div>
          </div>
        </div>

        {/* Footer Controls */}
        <footer className="flex items-center justify-between border-t border-line px-4 py-2.5">
          <div className="flex items-center gap-2 text-[11.5px] text-ink-3">
            <span
              className={`size-2 rounded-full ${
                !health ? "bg-red" : !health.groq_configured ? "bg-orange" : "bg-green"
              }`}
            />
            <span>{!health ? "API Offline" : `${health.indexed_chunks} indexed chunks`}</span>
          </div>

          <div className="flex items-center gap-1">
            <Button
              variant="quiet"
              size="xs"
              onClick={async () => {
                setMetricsModal({ open: true, data: null });
                const data = await fetchMetrics(apiKey).catch(() => null);
                setMetricsModal({ open: true, data });
              }}
              title="Telemetry Summary"
            >
              <Activity className="size-3.5" />
            </Button>
            <Button
              variant="quiet"
              size="xs"
              onClick={() => {
                setKeyDraft(apiKey);
                setKeyModalOpen(true);
              }}
              title="API Key Settings"
            >
              <KeyRound className="size-3.5" />
            </Button>
          </div>
        </footer>
      </aside>

      {/* Main Workspace */}
      <main className="relative flex min-w-0 flex-1 flex-col overflow-hidden">
        <div
          aria-hidden
          className="ambient-aurora pointer-events-none absolute -top-36 left-1/2 h-72 w-[760px] -translate-x-1/2"
        />

        {/* Topbar */}
        <header className="relative z-10 flex h-14 shrink-0 items-center justify-between gap-3 border-b border-line bg-canvas/85 px-4 backdrop-blur-md lg:px-6">
          <div className="flex items-center gap-2.5">
            <button
              type="button"
              onClick={() => setSidebarOpen(true)}
              className="rounded-control p-1.5 text-ink-2 hover:bg-hover lg:hidden"
              aria-label="Open sidebar"
            >
              <Menu className="size-4.5" />
            </button>
            <StatusPill tone="neutral" dot={false}>
              Matter: <strong className="font-semibold text-ink">{matterId}</strong>
            </StatusPill>
            {activeChat && (
              <span className="hidden max-w-[240px] truncate text-[12.5px] text-ink-3 sm:inline">
                / {activeChat.title}
              </span>
            )}
          </div>

          <SegmentedControl
            options={["auto", "fixed", "agentic"] as const}
            labels={MODE_LABELS}
            value={mode}
            onChange={setMode}
          />
        </header>

        {uploadNotice && (
          <div className="relative z-10 flex items-center justify-between gap-2 border-b border-line bg-green-tint/40 px-4 py-2 text-[12.5px] text-green lg:px-6">
            <StatusPill tone="green">{uploadNotice}</StatusPill>
            <button
              type="button"
              onClick={() => setUploadNotice(null)}
              className="rounded-md p-0.5 text-ink-3 hover:text-ink"
              aria-label="Dismiss upload notice"
            >
              <X className="size-3.5" />
            </button>
          </div>
        )}

        {/* Center Content: Onboarding Upload -> Question & Chat Feed */}
        <section className="relative z-10 flex-1 overflow-y-auto px-4 py-6 lg:px-8">
          {showOnboardingUpload ? (
            <div className="mx-auto flex min-h-full max-w-xl flex-col items-center justify-center py-4 text-center">
              <div className="gemini-gradient mb-4 flex size-14 items-center justify-center rounded-2xl text-white shadow-raised">
                <Sparkles className="size-7" />
              </div>
              <h2 className="gemini-title-gradient text-2xl font-semibold tracking-tight sm:text-3xl">
                Index Documents for &ldquo;{matterId}&rdquo;
              </h2>
              <p className="mt-2 mb-6 max-w-lg text-[13.5px] leading-relaxed text-ink-2">
                Upload your contracts, pleadings, or judgments first. Once encrypted and indexed,
                your documents appear under <strong className="text-ink">{matterId}</strong> in
                the sidebar and you can begin querying immediately.
              </p>

              <div className="w-full rounded-window bg-surface/75 p-5 shadow-card">
                <UploadPanel
                  matterId={matterId}
                  selectedFiles={selectedFiles}
                  onFilesChange={setSelectedFiles}
                  uploader={uploader}
                  onUploaderChange={setUploader}
                  strategy={strategy}
                  onStrategyChange={setStrategy}
                  consent={consent}
                  onConsentChange={setConsent}
                  uploadTask={uploadTask}
                  uploadError={uploadError}
                  onUpload={handleUpload}
                />
              </div>
            </div>
          ) : activeTurns.length === 0 ? (
            <div className="mx-auto flex h-full max-w-2xl flex-col items-center justify-center text-center">
              <div className="gemini-gradient mb-4 flex size-14 items-center justify-center rounded-2xl text-white shadow-raised">
                <Sparkles className="size-7" />
              </div>
              <h2 className="gemini-title-gradient text-2xl font-semibold tracking-tight sm:text-3xl">
                Grounded Legal Document Analysis
              </h2>
              <p className="mt-2.5 max-w-xl text-[14px] leading-relaxed text-ink-2">
                {docs.length} document{docs.length === 1 ? "" : "s"} indexed in{" "}
                <strong className="text-ink">{matterId}</strong>. Every claim is verified against
                retrieved passages with clickable page citations.
              </p>
              <div className="mt-6 flex flex-wrap justify-center gap-2">
                {STARTER_PROMPTS.map((prompt) => (
                  <button
                    key={prompt}
                    type="button"
                    onClick={() => setQueryInput(prompt)}
                    className="rounded-full border border-line bg-field px-3.5 py-2 text-[12.5px] text-ink-2 shadow-btn transition-colors hover:border-accent/50 hover:bg-hover hover:text-white"
                  >
                    {prompt}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="mx-auto flex max-w-3xl flex-col gap-6">
              {activeTurns.map((turn) => (
                <div key={turn.id} className="flex flex-col gap-3">
                  {/* User prompt bubble */}
                  <div className="ml-auto max-w-[80%] rounded-[18px] rounded-br-[4px] bg-field px-4 py-2.5 text-[14.5px] leading-relaxed text-ink shadow-hairline">
                    {turn.question}
                  </div>

                  {/* Assistant response card */}
                  <div className="rounded-window bg-surface/65 p-4 shadow-card sm:p-5">
                    <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                      <ThinkingTrace
                        steps={turn.traceSteps}
                        working={turn.streaming}
                        summaryLabel={
                          turn.streaming
                            ? "Analyzing matter documents"
                            : turn.routeReason
                              ? `Completed (${turn.routeReason})`
                              : "Completed"
                        }
                      />

                      <div className="flex flex-wrap items-center gap-1.5">
                        {turn.routeReason && <StatusPill tone="accent">{turn.routeReason}</StatusPill>}
                        {turn.citationValidation &&
                          (turn.citationValidation.unverified_citations?.length ? (
                            <StatusPill tone="orange">
                              Unverified ({turn.citationValidation.unverified_citations.length})
                            </StatusPill>
                          ) : turn.citationValidation.valid_citations?.length ? (
                            <StatusPill tone="green">
                              Citations verified ({turn.citationValidation.valid_citations.length})
                            </StatusPill>
                          ) : null)}
                      </div>
                    </div>

                    {turn.error ? (
                      <StatusPill tone="red">{turn.error}</StatusPill>
                    ) : (
                      <StreamedAnswer
                        text={turn.answer}
                        streaming={turn.streaming}
                        onInspectPage={inspectPage}
                      />
                    )}

                    {(turn.sources.length > 0 || turn.toolCalls.length > 0 || turn.passages.length > 0 || turn.metrics) && (
                      <div className="mt-4 space-y-3 border-t border-line pt-3">
                        {turn.sources.length > 0 && (
                          <div className="flex flex-wrap items-center gap-1.5 text-[12px] text-ink-3">
                            <span className="mr-1 font-medium text-ink-2">Sources:</span>
                            {turn.sources.map((s, idx) => (
                              <EntityChip
                                key={`${s.source}-${s.page}-${idx}`}
                                name={`${s.source} · p.${s.page}`}
                                color="#4285f4"
                                monogram={String(s.page)}
                                onClick={() => inspectPage(s.source, s.page)}
                              />
                            ))}
                          </div>
                        )}

                        {turn.toolCalls.length > 0 && <ToolTrace toolCalls={turn.toolCalls} />}

                        {turn.passages.length > 0 && (
                          <LegalContextCards passages={turn.passages} onInspectPage={inspectPage} />
                        )}

                        {turn.metrics && turn.metrics.total_sec !== undefined && (
                          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                            <div className="rounded-control bg-inset px-2.5 py-1.5 shadow-hairline">
                              <span className="block text-[10px] tracking-wider text-ink-3 uppercase">
                                Retrieval
                              </span>
                              <span className="text-[13px] font-semibold tabular-nums text-ink">
                                {Number(turn.metrics.retrieval_sec || 0).toFixed(2)}s
                              </span>
                            </div>
                            <div className="rounded-control bg-inset px-2.5 py-1.5 shadow-hairline">
                              <span className="block text-[10px] tracking-wider text-ink-3 uppercase">
                                Generation
                              </span>
                              <span className="text-[13px] font-semibold tabular-nums text-ink">
                                {Number(turn.metrics.generation_sec || 0).toFixed(2)}s
                              </span>
                            </div>
                            <div className="rounded-control bg-inset px-2.5 py-1.5 shadow-hairline">
                              <span className="block text-[10px] tracking-wider text-ink-3 uppercase">
                                Tokens
                              </span>
                              <span className="text-[13px] font-semibold tabular-nums text-ink">
                                {turn.metrics.total_tokens || 0}
                              </span>
                            </div>
                            <div className="rounded-control bg-inset px-2.5 py-1.5 shadow-hairline">
                              <span className="block text-[10px] tracking-wider text-ink-3 uppercase">
                                Est. Cost
                              </span>
                              <span className="text-[13px] font-semibold tabular-nums text-ink">
                                ${Number(turn.metrics.estimated_cost_usd || 0).toFixed(6)}
                              </span>
                            </div>
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                </div>
              ))}
              <div ref={feedEndRef} />
            </div>
          )}
        </section>

        {/* ChatGPT Composer with Gemini Animated Halo & LLM Pill */}
        {!showOnboardingUpload && (
          <section className="relative z-10 px-4 pt-2 pb-5 lg:px-8">
            <div className={`composer-glow mx-auto max-w-3xl shadow-overlay ${isStreaming ? "is-streaming" : ""}`}>
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  handleSubmit(queryInput);
                }}
                className="rounded-[20.5px] bg-field px-4 py-3"
              >
                <textarea
                  rows={2}
                  value={queryInput}
                  onChange={(e) => setQueryInput(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" && !e.shiftKey) {
                      e.preventDefault();
                      handleSubmit(queryInput);
                    }
                  }}
                  placeholder="Ask a legal question grounded in this matter's documents..."
                  maxLength={4000}
                  className="w-full resize-none bg-transparent text-[14.5px] leading-relaxed text-ink outline-none placeholder:text-ink-3"
                />
                <div className="mt-2 flex items-center justify-between gap-2 border-t border-line pt-2">
                  <div className="flex items-center gap-2 min-w-0">
                    <StatusPill tone={llmPillTone} className="max-w-[280px] truncate text-[11.5px]">
                      <span className="truncate">{llmPillLabel}</span>
                    </StatusPill>
                  </div>

                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() => {
                        setUploadError(null);
                        setUploadTask(null);
                        setUploadModalOpen(true);
                      }}
                      title="Upload more documents to this matter"
                      className="inline-flex h-8 items-center gap-1.5 rounded-full bg-surface px-2.5 text-[11.5px] font-medium text-ink-2 shadow-hairline transition-colors hover:bg-hover hover:text-ink"
                    >
                      <FilePlus2 className="size-3.5" />
                      <span className="hidden sm:inline">Add Docs</span>
                    </button>

                    <button
                      type="submit"
                      disabled={!queryInput.trim() || isStreaming}
                      aria-label="Send query"
                      className="gemini-gradient inline-flex size-8 items-center justify-center rounded-full text-white shadow-btn transition-transform hover:scale-105 disabled:opacity-40"
                    >
                      <ArrowUp className="size-4" />
                    </button>
                  </div>
                </div>
              </form>
            </div>
          </section>
        )}
      </main>

      {/* Right Slide-Over Page Inspector Drawer */}
      {drawer.open && (
        <aside className="fixed inset-y-0 right-0 z-30 flex w-[410px] max-w-[92vw] flex-col border-l border-line bg-[#1a1a1a] shadow-overlay lg:static">
          <div className="flex items-start justify-between gap-2 border-b border-line px-4 py-3.5">
            <div className="min-w-0">
              <span className="gemini-title-gradient text-[10.5px] font-bold tracking-wider uppercase">
                Source Inspection
              </span>
              <h3 className="mt-0.5 truncate text-[14px] font-semibold text-white">
                {drawer.sourceFile}
              </h3>
            </div>
            <button
              type="button"
              onClick={() => setDrawer((d) => ({ ...d, open: false }))}
              className="rounded-control p-1 text-ink-3 hover:bg-hover hover:text-ink"
              aria-label="Close page inspector"
            >
              <X className="size-4" />
            </button>
          </div>

          <div className="flex items-center justify-between border-b border-line bg-canvas px-4 py-2.5">
            <Button
              variant="secondary"
              size="xs"
              disabled={drawer.page <= 1 || drawer.loading}
              onClick={() => inspectPage(drawer.sourceFile, drawer.page - 1)}
            >
              <ChevronLeft className="size-3.5" />
              Prev
            </Button>
            <span className="text-[12.5px] font-semibold tabular-nums text-ink-2">
              Page {drawer.page}
            </span>
            <Button
              variant="secondary"
              size="xs"
              disabled={drawer.loading}
              onClick={() => inspectPage(drawer.sourceFile, drawer.page + 1)}
            >
              Next
              <ChevronRight className="size-3.5" />
            </Button>
          </div>

          <div className="flex-1 overflow-y-auto p-4">
            <pre className="font-sans text-[13.5px] leading-relaxed whitespace-pre-wrap break-words text-ink-2">
              {drawer.loading ? "Loading page text..." : drawer.text}
            </pre>
          </div>
        </aside>
      )}

      {/* Upload Additional Documents Modal */}
      {uploadModalOpen && (
        <div
          className="fixed inset-0 z-50 grid place-items-center bg-black/65 p-4 backdrop-blur-xs"
          onClick={() => setUploadModalOpen(false)}
        >
          <div
            className="w-full max-w-lg rounded-window bg-[#242424] shadow-overlay"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between border-b border-line px-5 py-3.5">
              <h3 className="text-[15px] font-semibold text-white">
                Upload Documents to &ldquo;{matterId}&rdquo;
              </h3>
              <button
                type="button"
                onClick={() => setUploadModalOpen(false)}
                className="rounded-control p-1 text-ink-3 hover:bg-hover hover:text-ink"
              >
                <X className="size-4" />
              </button>
            </div>
            <div className="p-5">
              <UploadPanel
                matterId={matterId}
                selectedFiles={selectedFiles}
                onFilesChange={setSelectedFiles}
                uploader={uploader}
                onUploaderChange={setUploader}
                strategy={strategy}
                onStrategyChange={setStrategy}
                consent={consent}
                onConsentChange={setConsent}
                uploadTask={uploadTask}
                uploadError={uploadError}
                onUpload={handleUpload}
              />
            </div>
          </div>
        </div>
      )}

      {/* API Key Modal */}
      {keyModalOpen && (
        <div
          className="fixed inset-0 z-50 grid place-items-center bg-black/65 p-4 backdrop-blur-xs"
          onClick={() => setKeyModalOpen(false)}
        >
          <div
            className="w-full max-w-md rounded-window bg-[#242424] shadow-overlay"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between border-b border-line px-4 py-3">
              <h3 className="text-[15px] font-semibold text-white">API Key Configuration</h3>
              <button
                type="button"
                onClick={() => setKeyModalOpen(false)}
                className="rounded-control p-1 text-ink-3 hover:bg-hover hover:text-ink"
              >
                <X className="size-4" />
              </button>
            </div>
            <div className="space-y-3 p-4 text-[13px] text-ink-2">
              <p>Set optional `INSCRIBE_API_KEY` (leave blank if auth is disabled locally):</p>
              <input
                type="password"
                value={keyDraft}
                onChange={(e) => setKeyDraft(e.target.value)}
                placeholder="Enter X-API-Key..."
                className="w-full rounded-control border border-line bg-page px-3 py-2 text-ink outline-none focus:border-accent"
              />
              <div className="flex gap-2">
                <Button
                  variant="accent"
                  size="sm"
                  onClick={() => {
                    const cleaned = keyDraft.trim();
                    setApiKey(cleaned);
                    if (cleaned) sessionStorage.setItem("inscribe_api_key", cleaned);
                    else sessionStorage.removeItem("inscribe_api_key");
                    setKeyModalOpen(false);
                  }}
                >
                  Save Key
                </Button>
                <Button variant="ghost" size="sm" onClick={() => setKeyDraft("")}>
                  Clear
                </Button>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Telemetry Summary Modal */}
      {metricsModal.open && (
        <div
          className="fixed inset-0 z-50 grid place-items-center bg-black/65 p-4 backdrop-blur-xs"
          onClick={() => setMetricsModal({ open: false, data: null })}
        >
          <div
            className="w-full max-w-md rounded-window bg-[#242424] shadow-overlay"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between border-b border-line px-4 py-3">
              <h3 className="text-[15px] font-semibold text-white">Telemetry Summary</h3>
              <button
                type="button"
                onClick={() => setMetricsModal({ open: false, data: null })}
                className="rounded-control p-1 text-ink-3 hover:bg-hover hover:text-ink"
              >
                <X className="size-4" />
              </button>
            </div>
            <div className="p-4 text-[13px] text-ink-2">
              {!metricsModal.data || !metricsModal.data.count ? (
                <p>No queries logged yet in telemetry.</p>
              ) : (
                <div className="grid grid-cols-2 gap-2.5">
                  <div className="rounded-control bg-inset p-2.5 shadow-hairline">
                    <span className="block text-[10.5px] text-ink-3 uppercase">Queries</span>
                    <span className="text-[15px] font-bold text-ink">{metricsModal.data.count}</span>
                  </div>
                  <div className="rounded-control bg-inset p-2.5 shadow-hairline">
                    <span className="block text-[10.5px] text-ink-3 uppercase">Avg Steps</span>
                    <span className="text-[15px] font-bold text-ink">{metricsModal.data.avg_steps}</span>
                  </div>
                  <div className="rounded-control bg-inset p-2.5 shadow-hairline">
                    <span className="block text-[10.5px] text-ink-3 uppercase">Avg Latency</span>
                    <span className="text-[15px] font-bold text-ink">{metricsModal.data.avg_total_sec}s</span>
                  </div>
                  <div className="rounded-control bg-inset p-2.5 shadow-hairline">
                    <span className="block text-[10.5px] text-ink-3 uppercase">P95 Latency</span>
                    <span className="text-[15px] font-bold text-ink">{metricsModal.data.p95_total_sec}s</span>
                  </div>
                  <div className="rounded-control bg-inset p-2.5 shadow-hairline">
                    <span className="block text-[10.5px] text-ink-3 uppercase">Avg Tokens</span>
                    <span className="text-[15px] font-bold text-ink">{metricsModal.data.avg_tokens_per_query}</span>
                  </div>
                  <div className="rounded-control bg-inset p-2.5 shadow-hairline">
                    <span className="block text-[10.5px] text-ink-3 uppercase">Total Cost</span>
                    <span className="text-[15px] font-bold text-ink">${metricsModal.data.total_cost_usd}</span>
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
