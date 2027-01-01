import { useEffect, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { AlertCircle, GitBranch, Loader2, ShieldCheck } from 'lucide-react';
import { api } from '../lib/api';
import type { QueryHistoryItem } from '../lib/types';
import { formatDateTime, formatLatency, formatPct } from '../lib/utils';
import { AgentTraceView } from '../components/AgentTraceView';
import { CitationCard } from '../components/CitationCard';
import { StatusBadge } from '../components/StatusBadge';

export function TracesPage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const [queries, setQueries] = useState<QueryHistoryItem[]>([]);
  const [selected, setSelected] = useState<QueryHistoryItem | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    api
      .listQueries(100)
      .then((rows) => {
        if (!active) return;
        setQueries(rows);
        const paramId = searchParams.get('queryId');
        const initial = (paramId ? rows.find((r) => r.id === paramId) : null) || rows[0] || null;
        setSelected(initial);
      })
      .catch((err) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : 'Failed to load execution traces.');
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [searchParams]);

  const handleSelect = (row: QueryHistoryItem) => {
    setSelected(row);
    setSearchParams({ queryId: row.id });
  };

  if (loading) {
    return (
      <div className="flex h-64 items-center justify-center text-slate-500">
        <Loader2 className="mr-2 h-5 w-5 animate-spin text-teal-700" />
        Loading agent traces...
      </div>
    );
  }

  return (
    <div className="space-y-6 animate-fade-up">
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-slate-900">Agent Execution Traces</h1>
        <p className="text-sm text-slate-600">
          Inspect real LangGraph routing, retrieval, relevance grading, CRAG rewrites, and
          deterministic claim verification steps for every executed query.
        </p>
      </div>

      {error && (
        <div role="alert" className="flex items-start gap-2 rounded-xl border border-rose-200 bg-rose-50 p-3.5 text-sm text-rose-800">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {queries.length === 0 ? (
        <div className="rounded-xl border border-slate-200 bg-white p-12 text-center shadow-xs">
          <GitBranch className="mx-auto h-9 w-9 text-slate-300" />
          <p className="mt-3 text-sm font-semibold text-slate-800">No execution traces recorded yet</p>
          <p className="mt-1 text-xs text-slate-500">
            Ask a question in the AI Chat interface to capture and inspect its full LangGraph trace.
          </p>
        </div>
      ) : (
        <div className="grid gap-5 lg:grid-cols-12">
          {/* Query list */}
          <aside className="lg:col-span-4 rounded-xl border border-slate-200 bg-white overflow-hidden shadow-xs">
            <div className="border-b border-slate-200 px-4 py-3 text-xs font-bold uppercase tracking-wide text-slate-500">
              Recorded Queries ({queries.length})
            </div>
            <div className="divide-y divide-slate-100 max-h-[680px] overflow-y-auto">
              {queries.map((q) => (
                <button
                  key={q.id}
                  type="button"
                  onClick={() => handleSelect(q)}
                  className={`w-full text-left px-4 py-3 transition-colors ${
                    selected?.id === q.id ? 'bg-teal-50/80' : 'hover:bg-slate-50'
                  }`}
                >
                  <p className="text-sm font-medium text-slate-900 line-clamp-2">{q.query}</p>
                  <div className="mt-1.5 flex flex-wrap items-center gap-1.5">
                    <StatusBadge
                      tone={q.status !== 'completed' ? 'rose' : q.refused ? 'amber' : 'emerald'}
                    >
                      {q.status !== 'completed'
                        ? 'failed'
                        : q.refused
                        ? 'refused'
                        : formatPct(q.verification?.accuracy ?? 0, 0)}
                    </StatusBadge>
                    <span className="text-[11px] font-mono text-slate-500">
                      {q.route} · {formatLatency(q.total_latency_ms)}
                    </span>
                  </div>
                  <p className="mt-1 text-[11px] text-slate-400">{formatDateTime(q.created_at)}</p>
                </button>
              ))}
            </div>
          </aside>

          {/* Detail panel */}
          <section className="lg:col-span-8 space-y-5">
            {selected && (
              <div className="rounded-xl border border-slate-200 bg-white p-5 sm:p-6 shadow-xs space-y-5">
                <div className="border-b border-slate-200 pb-4">
                  <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
                    <span className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                      Query
                    </span>
                    {selected.trace_id && (
                      <span className="font-mono text-[11px] text-slate-500">
                        OTel trace_id: {selected.trace_id}
                      </span>
                    )}
                  </div>
                  <h2 className="text-base font-bold text-slate-900">{selected.query}</h2>
                  {selected.error_message && (
                    <p className="mt-2 rounded-lg bg-rose-50 border border-rose-200 p-2.5 text-xs text-rose-800">
                      Error: {selected.error_message}
                    </p>
                  )}
                </div>

                <AgentTraceView
                  steps={selected.trace || []}
                  route={selected.route}
                  refused={selected.refused}
                  refusalReason={selected.refusal_reason}
                  rewriteCount={selected.rewrite_count}
                  rewrittenQueries={selected.rewritten_queries}
                  subQueries={selected.sub_queries}
                  relevanceScore={selected.relevance_score}
                  totalLatencyMs={selected.total_latency_ms}
                  usage={selected.usage}
                />

                {selected.citations && selected.citations.length > 0 && (
                  <div className="space-y-2.5 pt-3 border-t border-slate-200">
                    <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wide text-slate-500">
                      <ShieldCheck className="h-4 w-4 text-emerald-700" />
                      Claim Verification Details ({selected.verification?.verified_claims ?? 0}/
                      {selected.verification?.total_claims ?? 0})
                    </div>
                    <div className="space-y-2">
                      {selected.citations.map((claim, idx) => (
                        <CitationCard
                          key={idx}
                          claim={claim}
                          chunk={(selected.retrieved_chunks || []).find(
                            (c) => c.chunk_id === claim.chunk_id
                          )}
                          index={idx}
                        />
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}
          </section>
        </div>
      )}
    </div>
  );
}
