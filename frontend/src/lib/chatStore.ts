import type { TraceStep } from "@/components/primitives/ThinkingTrace";
import type { AgentToolCall } from "@/components/primitives/ToolTrace";
import type { RetrievedPassage } from "@/components/primitives/LegalContextCards";
import type { CitationValidation, QueryMetrics, SourceRef } from "@/lib/api";

export interface ChatTurn {
  id: string;
  question: string;
  answer: string;
  streaming: boolean;
  error?: string;
  routeReason?: string;
  traceSteps: TraceStep[];
  toolCalls: AgentToolCall[];
  sources: SourceRef[];
  passages: RetrievedPassage[];
  citationValidation?: CitationValidation;
  metrics?: QueryMetrics;
}

export interface ChatSession {
  id: string;
  matterId: string;
  title: string;
  createdAt: number;
  updatedAt: number;
  turns: ChatTurn[];
}

const STORAGE_KEY = "inscribe_chats_by_matter_v1";

function readAll(): Record<string, ChatSession[]> {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === "object" ? parsed : {};
  } catch {
    return {};
  }
}

function writeAll(data: Record<string, ChatSession[]>) {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(data));
  } catch {
    /* ignore storage quota errors */
  }
}

/** Load persisted chat sessions for a single matter (clean swap point for /api/v1/chats later). */
export function loadMatterChats(matterId: string): ChatSession[] {
  const all = readAll();
  const list = Array.isArray(all[matterId]) ? all[matterId] : [];
  return list
    .map((chat) => ({
      ...chat,
      // Never leave a persisted turn stuck in streaming=true after a page reload
      turns: (chat.turns || []).map((t) => ({ ...t, streaming: false })),
    }))
    .sort((a, b) => b.updatedAt - a.updatedAt);
}

export function saveMatterChats(matterId: string, chats: ChatSession[]): void {
  const all = readAll();
  all[matterId] = chats;
  writeAll(all);
}

export function deriveChatTitle(question: string): string {
  const clean = question.replace(/\s+/g, " ").trim();
  if (clean.length <= 44) return clean || "Untitled Chat";
  return `${clean.slice(0, 44).trimEnd()}…`;
}
