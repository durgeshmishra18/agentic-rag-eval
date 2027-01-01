import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  AlertCircle,
  ArrowRight,
  Clock,
  FileText,
  FlaskConical,
  Layers,
  Loader2,
  MessageSquareText,
  ShieldCheck,
} from 'lucide-react';
import { api } from '../lib/api';
import type { AnalyticsOverview, HealthResponse, PublicSystemConfig } from '../lib/types';
import { formatCost, formatDateTime, formatLatency, formatPct } from '../lib/utils';
import { StatusBadge } from '../components/StatusBadge';

export function DashboardPage() {
  const [overview, setOverview] = useState<AnalyticsOverview | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [sysConfig, setSysConfig] = useState<PublicSystemConfig | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    Promise.all([api.analyticsOverview(), api.health(), api.systemConfig()])
      .then(([ov, hl, cfg]) => {
        if (!active) return;
        setOverview(ov);
        setHealth(hl);
        setSysConfig(cfg);
      })
      .catch((err: unknown) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : 'Failed to load dashboard data.');
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  if (loading) {
    return (
      <div className="flex h-64 items-center justify-center text-slate-500">
        <Loader2 className="mr-2 h-5 w-5 animate-spin text-teal-700" />
        Loading dashboard...
      </div>
    );
  }

  if (error || !overview) {
    return (
      <div className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800 flex items-center gap-2">
        <AlertCircle className="h-4 w-4 shrink-0" />
        {error || 'Unable to load dashboard.'}
      </div>
    );
  }

  const latestBench = overview.automated_metrics.latest_retrieval_benchmark;
  const bestHybrid = latestBench?.arms.find((a) => a.arm_name === 'hybrid_rrf_rerank')
    || latestBench?.arms.find((a) => a.arm_name === 'hybrid_rrf')
    || latestBench?.arms[0];

  const kpis = [
    {
      label: 'Uploaded Documents',
      value: String(overview.kpis.total_documents),
      sub: `${overview.kpis.indexed_documents} indexed · ${overview.kpis.failed_documents} failed`,
      icon: FileText,
    },
    {
      label: 'Indexed Chunks',
      value: String(overview.kpis.total_chunks),
      sub: 'Dense + BM25 vectors',
      icon: Layers,
    },
    {
      label: 'Questions Asked',
      value: String(overview.kpis.total_queries),
      sub: `${overview.kpis.failed_queries} failed · ${overview.automated_metrics.refusal_count} refused`,
      icon: MessageSquareText,
    },
    {
      label: 'Avg Response Latency',
      value: formatLatency(overview.operational_metrics.avg_latency_ms),
      sub: `P95: ${formatLatency(overview.operational_metrics.p95_latency_ms)}`,
      icon: Clock,
    },
  ];

  return (
    <div className="space-y-6 animate-fade-up">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">Dashboard</h1>
          <p className="text-sm text-slate-600">
            Workspace overview, runtime health, and latest retrieval performance.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {health && (
            <StatusBadge tone={health.qdrant_ok ? 'emerald' : 'rose'}>
              Qdrant: {health.qdrant_ok ? 'Healthy' : 'Unreachable'}
            </StatusBadge>
          )}
          {sysConfig && (
            <StatusBadge tone={sysConfig.llm_key_configured ? 'teal' : 'amber'}>
              LLM: {sysConfig.llm_provider}/{sysConfig.llm_model}
              {!sysConfig.llm_key_configured ? ' (key missing)' : ''}
            </StatusBadge>
          )}
        </div>
      </div>

      {/* Warning if LLM key missing */}
      {sysConfig && !sysConfig.llm_key_configured && (
        <div className="rounded-xl border border-amber-200 bg-amber-50 p-4 text-xs text-amber-900 flex items-start gap-2.5">
          <AlertCircle className="h-4 w-4 shrink-0 mt-0.5 text-amber-700" />
          <div>
            <p className="font-semibold">LLM API key not configured for {sysConfig.llm_provider}</p>
            <p className="mt-0.5 text-amber-800">
              Document uploads, chunking, hybrid retrieval, and retrieval ablation experiments work
              immediately. Set the API key in your backend <code>.env</code> file to enable live
              answer generation in AI Chat.
            </p>
          </div>
        </div>
      )}

      {/* KPI Strip */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {kpis.map(({ label, value, sub, icon: Icon }) => (
          <div key={label} className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-slate-500">{label}</span>
              <Icon className="h-4 w-4 text-teal-700" />
            </div>
            <p className="mt-2 font-mono text-2xl font-bold text-slate-900">{value}</p>
            <p className="mt-1 text-xs text-slate-500">{sub}</p>
          </div>
        ))}
      </div>

      {/* Performance indicators */}
      <div className="grid gap-4 lg:grid-cols-3">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wide text-slate-500">
            <ShieldCheck className="h-4 w-4 text-emerald-700" /> Automated Verification
          </div>
          <p className="mt-3 font-mono text-3xl font-bold text-slate-900">
            {formatPct(overview.automated_metrics.citation_accuracy)}
          </p>
          <p className="mt-1 text-xs text-slate-600">
            {overview.automated_metrics.verified_claims} verified ·{' '}
            {overview.automated_metrics.rejected_claims} rejected claims
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wide text-slate-500">
            <FlaskConical className="h-4 w-4 text-sky-700" /> Latest Retrieval Benchmark
          </div>
          {bestHybrid ? (
            <>
              <p className="mt-3 font-mono text-3xl font-bold text-slate-900">
                {formatPct(bestHybrid.recall_at_k)}
              </p>
              <p className="mt-1 text-xs text-slate-600">
                Recall@{latestBench?.top_k} ({bestHybrid.arm_name}) · MRR{' '}
                {bestHybrid.mrr_at_k.toFixed(3)} · NDCG {bestHybrid.ndcg_at_k.toFixed(3)}
              </p>
            </>
          ) : (
            <div className="mt-3">
              <p className="text-sm text-slate-500">No retrieval experiment run yet.</p>
              <Link
                to="/app/experiments"
                className="mt-2 inline-flex items-center gap-1 text-xs font-semibold text-teal-700 hover:underline"
              >
                Run ablation benchmark <ArrowRight className="h-3.5 w-3.5" />
              </Link>
            </div>
          )}
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="text-xs font-semibold uppercase tracking-wide text-slate-500">
            Token Usage &amp; Est. Cost
          </div>
          <p className="mt-3 font-mono text-3xl font-bold text-slate-900">
            {overview.operational_metrics.total_tokens.toLocaleString()}
          </p>
          <p className="mt-1 text-xs text-slate-600">
            Estimated cost: <span className="font-mono font-medium">{formatCost(overview.operational_metrics.estimated_cost_usd)}</span>
          </p>
        </div>
      </div>

      {/* Recent lists */}
      <div className="grid gap-6 lg:grid-cols-2">
        {/* Recent queries */}
        <section className="rounded-xl border border-slate-200 bg-white shadow-xs">
          <div className="flex items-center justify-between border-b border-slate-200 px-5 py-3.5">
            <h2 className="text-sm font-bold text-slate-900">Recent Queries</h2>
            <Link to="/app/chat" className="text-xs font-semibold text-teal-700 hover:underline">
              Open Chat
            </Link>
          </div>
          <div className="divide-y divide-slate-100">
            {overview.recent_queries.length === 0 ? (
              <p className="p-5 text-sm text-slate-500">No queries executed yet.</p>
            ) : (
              overview.recent_queries.map((q) => (
                <div key={q.id} className="px-5 py-3.5">
                  <div className="flex items-start justify-between gap-3">
                    <Link
                      to={`/app/traces?queryId=${encodeURIComponent(q.id)}`}
                      className="text-sm font-medium text-slate-900 hover:text-teal-700 line-clamp-1"
                    >
                      {q.query}
                    </Link>
                    <StatusBadge tone={q.status !== 'completed' ? 'rose' : q.refused ? 'amber' : 'emerald'}>
                      {q.status !== 'completed' ? 'Failed' : q.refused ? 'Refused' : formatPct(q.citation_accuracy, 0)}
                    </StatusBadge>
                  </div>
                  <p className="mt-1 text-xs text-slate-500">
                    {q.route} · {formatLatency(q.total_latency_ms)} · {formatDateTime(q.created_at)}
                  </p>
                </div>
              ))
            )}
          </div>
        </section>

        {/* Recent documents */}
        <section className="rounded-xl border border-slate-200 bg-white shadow-xs">
          <div className="flex items-center justify-between border-b border-slate-200 px-5 py-3.5">
            <h2 className="text-sm font-bold text-slate-900">Recent Document Uploads</h2>
            <Link to="/app/documents" className="text-xs font-semibold text-teal-700 hover:underline">
              Manage Docs
            </Link>
          </div>
          <div className="divide-y divide-slate-100">
            {overview.recent_documents.length === 0 ? (
              <p className="p-5 text-sm text-slate-500">
                No documents uploaded yet. Upload a PDF, Markdown, TXT, or DOCX file to begin.
              </p>
            ) : (
              overview.recent_documents.map((d) => (
                <div key={d.doc_id} className="px-5 py-3.5 flex items-center justify-between gap-3">
                  <div className="min-w-0">
                    <p className="truncate text-sm font-medium text-slate-900">{d.filename}</p>
                    <p className="text-xs text-slate-500">
                      {d.file_type.toUpperCase()} · {d.chunk_count} chunks · {formatDateTime(d.created_at)}
                    </p>
                  </div>
                  <StatusBadge
                    tone={d.status === 'indexed' ? 'emerald' : d.status === 'failed' ? 'rose' : 'sky'}
                  >
                    {d.status}
                  </StatusBadge>
                </div>
              ))
            )}
          </div>
        </section>
      </div>
    </div>
  );
}
