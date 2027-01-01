import { useCallback, useEffect, useRef, useState, type FormEvent } from 'react';
import {
  AlertCircle,
  GitBranch,
  Loader2,
  MessageSquarePlus,
  Send,
  ShieldAlert,
  ShieldCheck,
  ThumbsDown,
  ThumbsUp,
  Trash2,
} from 'lucide-react';
import { api, ApiError } from '../lib/api';
import type {
  CollectionItem,
  ConversationSummary,
  QueryHistoryItem,
  QueryResponse,
  RetrievalMode,
  TraceStep,
} from '../lib/types';
import { formatCost, formatDateTime, formatLatency, formatPct } from '../lib/utils';
import { CitationCard } from '../components/CitationCard';
import { AgentTraceView } from '../components/AgentTraceView';
import { StatusBadge } from '../components/StatusBadge';

export function ChatPage() {
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [collections, setCollections] = useState<CollectionItem[]>([]);
  const [activeConvId, setActiveConvId] = useState<string | null>(null);
  const [messages, setMessages] = useState<QueryHistoryItem[]>([]);

  const [question, setQuestion] = useState('');
  const [mode, setMode] = useState<RetrievalMode>('hybrid');
  const [useReranker, setUseReranker] = useState(false);
  const [topK, setTopK] = useState(5);
  const [collectionId, setCollectionId] = useState('');

  const [streaming, setStreaming] = useState(false);
  const [liveNodes, setLiveNodes] = useState<TraceStep[]>([]);
  const [pendingQuestion, setPendingQuestion] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [expandedTraceId, setExpandedTraceId] = useState<string | null>(null);

  const bottomRef = useRef<HTMLDivElement>(null);

  const loadSidebar = useCallback(async () => {
    try {
      const [convs, cols] = await Promise.all([api.listConversations(), api.listCollections()]);
      setConversations(convs);
      setCollections(cols);
    } catch {
      // ignore initial sidebar errors
    }
  }, []);

  useEffect(() => {
    loadSidebar();
  }, [loadSidebar]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, liveNodes, pendingQuestion]);

  const selectConversation = async (convId: string) => {
    setError(null);
    setActiveConvId(convId);
    try {
      const detail = await api.getConversation(convId);
      setMessages(detail.messages);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Unable to load conversation.');
    }
  };

  const handleNewChat = () => {
    setActiveConvId(null);
    setMessages([]);
    setExpandedTraceId(null);
    setError(null);
  };

  const handleDeleteConversation = async (id: string) => {
    try {
      await api.deleteConversation(id);
      if (activeConvId === id) handleNewChat();
      await loadSidebar();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Failed to delete conversation.');
    }
  };

  const handleFeedback = async (queryId: string, rating: 1 | -1) => {
    try {
      const updated = await api.submitFeedback(queryId, { human_rating: rating });
      setMessages((prev) => prev.map((m) => (m.id === queryId ? updated : m)));
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Failed to save rating.');
    }
  };

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    const trimmed = question.trim();
    if (!trimmed || streaming) return;

    setError(null);
    setQuestion('');
    setStreaming(true);
    setPendingQuestion(trimmed);
    setLiveNodes([]);

    let resolvedConvId = activeConvId;

    try {
      await api.streamQuery(
        {
          query: trimmed,
          conversation_id: activeConvId,
          collection_id: collectionId || null,
          mode,
          use_reranker: useReranker,
          top_k: topK,
          include_chunks: true,
          include_trace: true,
        },
        {
          onMeta: (cid) => {
            resolvedConvId = cid;
            setActiveConvId(cid);
          },
          onNode: (_node, step) => {
            if (step) {
              setLiveNodes((prev) => [...prev, step]);
            }
          },
          onFinal: (resp: QueryResponse) => {
            const historyItem: QueryHistoryItem = {
              ...resp,
              id: resp.id || `tmp-${Date.now()}`,
              retrieval_mode: mode,
              use_reranker: useReranker,
              top_k: topK,
              status: 'completed',
              error_message: null,
              human_rating: null,
              human_faithfulness: null,
              human_answer_relevance: null,
              human_notes: null,
              created_at: new Date().toISOString(),
            };
            setMessages((prev) => [...prev, historyItem]);
            setPendingQuestion(null);
            setLiveNodes([]);
            if (resolvedConvId) setActiveConvId(resolvedConvId);
            loadSidebar();
          },
          onError: (msg) => {
            setError(msg);
            setPendingQuestion(null);
            setLiveNodes([]);
          },
        }
      );
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Failed to execute RAG query.');
      setPendingQuestion(null);
      setLiveNodes([]);
    } finally {
      setStreaming(false);
    }
  };

  return (
    <div className="flex flex-col lg:flex-row gap-5 h-[calc(100vh-7rem)] min-h-[600px] animate-fade-up">
      {/* Conversation Sidebar */}
      <aside className="lg:w-64 shrink-0 rounded-xl border border-slate-200 bg-white flex flex-col overflow-hidden shadow-xs">
        <div className="border-b border-slate-200 p-3">
          <button
            type="button"
            onClick={handleNewChat}
            className="flex w-full items-center justify-center gap-2 rounded-lg bg-teal-700 px-3 py-2 text-xs font-semibold text-white hover:bg-teal-800 transition-colors"
          >
            <MessageSquarePlus className="h-4 w-4" /> New Conversation
          </button>
        </div>
        <div className="flex-1 overflow-y-auto p-2 space-y-1">
          {conversations.length === 0 ? (
            <p className="p-3 text-xs text-slate-500 text-center">No saved conversations yet.</p>
          ) : (
            conversations.map((c) => (
              <div
                key={c.id}
                className={`group flex items-center justify-between rounded-lg px-2.5 py-2 text-xs transition-colors ${
                  activeConvId === c.id
                    ? 'bg-teal-50 text-teal-900 border border-teal-100'
                    : 'text-slate-700 hover:bg-slate-100 border border-transparent'
                }`}
              >
                <button
                  type="button"
                  onClick={() => selectConversation(c.id)}
                  className="min-w-0 flex-1 text-left"
                >
                  <p className="truncate font-medium">{c.title}</p>
                  <p className="text-[11px] text-slate-500">
                    {c.message_count} turn{c.message_count === 1 ? '' : 's'}
                  </p>
                </button>
                <button
                  type="button"
                  aria-label={`Delete conversation ${c.title}`}
                  onClick={() => handleDeleteConversation(c.id)}
                  className="ml-1.5 rounded p-1 text-slate-400 hover:bg-rose-50 hover:text-rose-700"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </div>
            ))
          )}
        </div>
      </aside>

      {/* Main chat pane */}
      <section className="flex-1 min-w-0 rounded-xl border border-slate-200 bg-white flex flex-col overflow-hidden shadow-xs">
        {/* Controls toolbar */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 bg-slate-50/70 px-4 py-2.5 text-xs">
          <div className="flex flex-wrap items-center gap-2.5">
            <label className="flex items-center gap-1.5 font-medium text-slate-700">
              Mode:
              <select
                aria-label="Retrieval mode"
                value={mode}
                onChange={(e) => setMode(e.target.value as RetrievalMode)}
                className="rounded-md border border-slate-300 bg-white px-2 py-1 text-xs font-medium"
              >
                <option value="hybrid">Hybrid RRF</option>
                <option value="dense">Dense (BGE)</option>
                <option value="sparse">Sparse (BM25)</option>
              </select>
            </label>

            <label className="flex items-center gap-1.5 font-medium text-slate-700">
              Top-K:
              <select
                aria-label="Top K"
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
                className="rounded-md border border-slate-300 bg-white px-2 py-1 font-mono text-xs"
              >
                {[3, 5, 8, 10].map((k) => (
                  <option key={k} value={k}>
                    {k}
                  </option>
                ))}
              </select>
            </label>

            <label className="flex items-center gap-1.5 font-medium text-slate-700 cursor-pointer">
              <input
                type="checkbox"
                checked={useReranker}
                onChange={(e) => setUseReranker(e.target.checked)}
                className="rounded border-slate-300 text-teal-700"
              />
              Reranker
            </label>

            <label className="flex items-center gap-1.5 font-medium text-slate-700">
              Collection:
              <select
                aria-label="Collection scope"
                value={collectionId}
                onChange={(e) => setCollectionId(e.target.value)}
                className="rounded-md border border-slate-300 bg-white px-2 py-1 text-xs max-w-[160px]"
              >
                <option value="">All collections</option>
                {collections.map((c) => (
                  <option key={c.id} value={c.id}>
                    {c.name}
                  </option>
                ))}
              </select>
            </label>
          </div>
          <span className="text-[11px] font-medium text-slate-500">
            Streaming real LangGraph traces
          </span>
        </div>

        {/* Messages area */}
        <div className="flex-1 overflow-y-auto p-4 sm:p-6 space-y-6">
          {messages.length === 0 && !pendingQuestion && (
            <div className="flex h-full flex-col items-center justify-center text-center max-w-md mx-auto">
              <div className="flex h-12 w-12 items-center justify-center rounded-2xl bg-teal-50 text-teal-700 mb-3">
                <ShieldCheck className="h-6 w-6" />
              </div>
              <h2 className="text-lg font-bold text-slate-900">Ask your documents anything</h2>
              <p className="mt-1.5 text-sm text-slate-600">
                Every factual claim is verified deterministically against retrieved source passages.
                If evidence is insufficient, the agent rewrites the query or refuses safely.
              </p>
            </div>
          )}

          {messages.map((msg) => {
            const chunkMap = new Map(
              (msg.retrieved_chunks || []).map((c) => [c.chunk_id, c])
            );
            const traceOpen = expandedTraceId === msg.id;

            return (
              <div key={msg.id} className="space-y-4">
                {/* User bubble */}
                <div className="flex justify-end">
                  <div className="max-w-2xl rounded-2xl rounded-tr-sm bg-slate-900 px-4 py-3 text-sm text-white">
                    {msg.query}
                  </div>
                </div>

                {/* Assistant grounded response */}
                <div className="space-y-3 rounded-2xl border border-slate-200 bg-slate-50/40 p-4 sm:p-5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      {msg.refused ? (
                        <StatusBadge tone="rose">
                          <ShieldAlert className="h-3.5 w-3.5" /> Calibrated Refusal
                        </StatusBadge>
                      ) : (
                        <StatusBadge tone={msg.verification?.all_verified ? 'emerald' : 'amber'}>
                          <ShieldCheck className="h-3.5 w-3.5" />
                          {msg.verification?.verified_claims ?? 0}/
                          {msg.verification?.total_claims ?? 0} claims verified (
                          {formatPct(msg.verification?.accuracy ?? 0, 0)})
                        </StatusBadge>
                      )}
                      <StatusBadge tone="teal">{msg.route}</StatusBadge>
                      {msg.rewrite_count > 0 && (
                        <StatusBadge tone="amber">
                          {msg.rewrite_count} rewrite{msg.rewrite_count === 1 ? '' : 's'}
                        </StatusBadge>
                      )}
                    </div>
                    <span className="font-mono text-[11px] text-slate-500">
                      {formatLatency(msg.total_latency_ms)} · {msg.usage?.total_tokens ?? 0} tok ·{' '}
                      {formatCost(msg.usage?.estimated_cost_usd ?? 0)}
                    </span>
                  </div>

                  <p className="whitespace-pre-wrap text-sm text-slate-900 leading-relaxed">
                    {msg.answer}
                  </p>

                  {/* Citations */}
                  {msg.citations && msg.citations.length > 0 && (
                    <div className="space-y-2 pt-2">
                      <p className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                        Verified &amp; Checked Claim Citations
                      </p>
                      <div className="space-y-2">
                        {msg.citations.map((claim, i) => (
                          <CitationCard
                            key={`${msg.id}-c-${i}`}
                            claim={claim}
                            chunk={chunkMap.get(claim.chunk_id)}
                            index={i}
                          />
                        ))}
                      </div>
                    </div>
                  )}

                  {/* Action footer */}
                  <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-200/70 pt-3">
                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        onClick={() => setExpandedTraceId(traceOpen ? null : msg.id)}
                        className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
                      >
                        <GitBranch className="h-3.5 w-3.5 text-teal-700" />
                        {traceOpen ? 'Hide Execution Trace' : 'Inspect Execution Trace'}
                      </button>
                      <span className="text-[11px] text-slate-400">
                        {formatDateTime(msg.created_at)}
                      </span>
                    </div>

                    {/* Manual human rating */}
                    {!msg.id.startsWith('tmp-') && (
                      <div className="flex items-center gap-1.5 text-xs text-slate-500">
                        <span className="text-[11px] mr-1">Manual eval:</span>
                        <button
                          type="button"
                          aria-label="Mark answer helpful"
                          onClick={() => handleFeedback(msg.id, 1)}
                          className={`rounded-md border p-1.5 ${
                            msg.human_rating === 1
                              ? 'border-emerald-300 bg-emerald-50 text-emerald-700'
                              : 'border-slate-200 bg-white text-slate-500 hover:bg-slate-100'
                          }`}
                        >
                          <ThumbsUp className="h-3.5 w-3.5" />
                        </button>
                        <button
                          type="button"
                          aria-label="Mark answer unhelpful"
                          onClick={() => handleFeedback(msg.id, -1)}
                          className={`rounded-md border p-1.5 ${
                            msg.human_rating === -1
                              ? 'border-rose-300 bg-rose-50 text-rose-700'
                              : 'border-slate-200 bg-white text-slate-500 hover:bg-slate-100'
                          }`}
                        >
                          <ThumbsDown className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    )}
                  </div>

                  {traceOpen && (
                    <div className="pt-3 border-t border-slate-200">
                      <AgentTraceView
                        steps={msg.trace || []}
                        route={msg.route}
                        refused={msg.refused}
                        refusalReason={msg.refusal_reason}
                        rewriteCount={msg.rewrite_count}
                        rewrittenQueries={msg.rewritten_queries}
                        subQueries={msg.sub_queries}
                        relevanceScore={msg.relevance_score}
                        totalLatencyMs={msg.total_latency_ms}
                        usage={msg.usage}
                      />
                    </div>
                  )}
                </div>
              </div>
            );
          })}

          {/* Live streaming preview */}
          {pendingQuestion && (
            <div className="space-y-4">
              <div className="flex justify-end">
                <div className="max-w-2xl rounded-2xl rounded-tr-sm bg-slate-900 px-4 py-3 text-sm text-white">
                  {pendingQuestion}
                </div>
              </div>
              <div className="rounded-2xl border border-sky-200 bg-sky-50/40 p-4 space-y-3">
                <div className="flex items-center gap-2 text-xs font-semibold text-sky-900">
                  <Loader2 className="h-4 w-4 animate-spin text-sky-700" />
                  Executing LangGraph Agentic RAG Pipeline...
                </div>
                <AgentTraceView steps={liveNodes} live />
              </div>
            </div>
          )}

          {error && (
            <div role="alert" className="flex items-start gap-2 rounded-xl border border-rose-200 bg-rose-50 p-3.5 text-sm text-rose-800">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
              <span>{error}</span>
            </div>
          )}
          <div ref={bottomRef} />
        </div>

        {/* Input box */}
        <form onSubmit={handleSubmit} className="border-t border-slate-200 bg-white p-3 sm:p-4">
          <div className="flex items-end gap-2">
            <textarea
              rows={2}
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault();
                  void handleSubmit(e as unknown as FormEvent);
                }
              }}
              placeholder="Ask a question grounded in your uploaded documents..."
              aria-label="Ask a question"
              className="flex-1 resize-none rounded-xl border border-slate-300 px-3.5 py-2.5 text-sm outline-none focus:border-teal-600 focus:ring-2 focus:ring-teal-100"
            />
            <button
              type="submit"
              disabled={streaming || !question.trim()}
              aria-label="Send question"
              className="inline-flex h-11 items-center gap-2 rounded-xl bg-teal-700 px-4 text-sm font-semibold text-white hover:bg-teal-800 disabled:opacity-50 transition-colors shrink-0"
            >
              {streaming ? <Loader2 className="h-4 w-4 animate-spin" /> : <Send className="h-4 w-4" />}
              <span className="hidden sm:inline">Ask</span>
            </button>
          </div>
        </form>
      </section>
    </div>
  );
}
