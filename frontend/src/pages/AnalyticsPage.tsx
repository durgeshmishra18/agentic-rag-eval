import { useEffect, useState } from 'react';
import { AlertCircle, BarChart3, Bot, Loader2, UserCheck } from 'lucide-react';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api } from '../lib/api';
import type { AnalyticsOverview } from '../lib/types';
import { formatCost, formatLatency, formatPct } from '../lib/utils';
import { StatusBadge } from '../components/StatusBadge';

export function AnalyticsPage() {
  const [data, setData] = useState<AnalyticsOverview | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    api
      .analyticsOverview()
      .then((res) => {
        if (active) setData(res);
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : 'Failed to load analytics.');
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
        Loading evaluation analytics...
      </div>
    );
  }

  if (error || !data) {
    return (
      <div role="alert" className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800 flex items-center gap-2">
        <AlertCircle className="h-4 w-4 shrink-0" />
        {error || 'Unable to load analytics.'}
      </div>
    );
  }

  const auto = data.automated_metrics;
  const manual = data.manual_metrics;
  const ops = data.operational_metrics;

  return (
    <div className="space-y-6 animate-fade-up">
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-slate-900">
          Evaluation &amp; Analytics
        </h1>
        <p className="text-sm text-slate-600">
          Quantitative retrieval, generation verification, and operational telemetry — with
          automated metrics strictly separated from manual human evaluations.
        </p>
      </div>

      {/* Automated vs Manual Metric Cards */}
      <div className="grid gap-5 lg:grid-cols-2">
        {/* Automated */}
        <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-bold text-slate-900 flex items-center gap-2">
              <Bot className="h-4 w-4 text-teal-700" /> Automatically Computed Metrics
            </h2>
            <StatusBadge tone="teal">Deterministic + Pipeline</StatusBadge>
          </div>
          <div className="grid grid-cols-2 gap-3 text-sm">
            <div className="rounded-lg bg-slate-50 p-3">
              <p className="text-xs text-slate-500">Citation Accuracy</p>
              <p className="mt-1 font-mono text-xl font-bold text-slate-900">
                {formatPct(auto.citation_accuracy)}
              </p>
              <p className="text-[11px] text-slate-500">
                {auto.verified_claims} verified / {auto.rejected_claims} rejected
              </p>
            </div>
            <div className="rounded-lg bg-slate-50 p-3">
              <p className="text-xs text-slate-500">Refusal Rate</p>
              <p className="mt-1 font-mono text-xl font-bold text-slate-900">
                {formatPct(auto.refusal_rate)}
              </p>
              <p className="text-[11px] text-slate-500">{auto.refusal_count} refusals</p>
            </div>
            <div className="rounded-lg bg-slate-50 p-3">
              <p className="text-xs text-slate-500">Avg Context Relevance</p>
              <p className="mt-1 font-mono text-xl font-bold text-slate-900">
                {auto.avg_relevance_score !== null ? auto.avg_relevance_score.toFixed(3) : '—'}
              </p>
              <p className="text-[11px] text-slate-500">CRAG grader score</p>
            </div>
            <div className="rounded-lg bg-slate-50 p-3">
              <p className="text-xs text-slate-500">Rewrites / Multi-hop</p>
              <p className="mt-1 font-mono text-xl font-bold text-slate-900">
                {auto.total_rewrites} / {auto.multi_hop_count}
              </p>
              <p className="text-[11px] text-slate-500">Corrective actions</p>
            </div>
          </div>
        </section>

        {/* Manual */}
        <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-bold text-slate-900 flex items-center gap-2">
              <UserCheck className="h-4 w-4 text-amber-700" /> Manually Evaluated Metrics
            </h2>
            <StatusBadge tone="amber">Human Feedback</StatusBadge>
          </div>
          <div className="grid grid-cols-2 gap-3 text-sm">
            <div className="rounded-lg bg-amber-50/50 border border-amber-100 p-3">
              <p className="text-xs text-slate-600">Approval Rate</p>
              <p className="mt-1 font-mono text-xl font-bold text-slate-900">
                {formatPct(manual.approval_rate)}
              </p>
              <p className="text-[11px] text-slate-500">{manual.rated_queries} rated queries</p>
            </div>
            <div className="rounded-lg bg-amber-50/50 border border-amber-100 p-3">
              <p className="text-xs text-slate-600">Thumbs Up / Down</p>
              <p className="mt-1 font-mono text-xl font-bold text-slate-900">
                {manual.thumbs_up} / {manual.thumbs_down}
              </p>
              <p className="text-[11px] text-slate-500">Submitted in AI Chat</p>
            </div>
            <div className="rounded-lg bg-amber-50/50 border border-amber-100 p-3">
              <p className="text-xs text-slate-600">Human Faithfulness</p>
              <p className="mt-1 font-mono text-xl font-bold text-slate-900">
                {manual.avg_human_faithfulness !== null
                  ? manual.avg_human_faithfulness.toFixed(2)
                  : '—'}
              </p>
              <p className="text-[11px] text-slate-500">Optional API feedback</p>
            </div>
            <div className="rounded-lg bg-amber-50/50 border border-amber-100 p-3">
              <p className="text-xs text-slate-600">Human Answer Relevance</p>
              <p className="mt-1 font-mono text-xl font-bold text-slate-900">
                {manual.avg_human_answer_relevance !== null
                  ? manual.avg_human_answer_relevance.toFixed(2)
                  : '—'}
              </p>
              <p className="text-[11px] text-slate-500">Optional API feedback</p>
            </div>
          </div>
        </section>
      </div>

      {/* Operational KPI strip */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-5">
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
          <p className="text-xs text-slate-500">Avg Latency</p>
          <p className="mt-1 font-mono text-lg font-bold">{formatLatency(ops.avg_latency_ms)}</p>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
          <p className="text-xs text-slate-500">P95 Latency</p>
          <p className="mt-1 font-mono text-lg font-bold">{formatLatency(ops.p95_latency_ms)}</p>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
          <p className="text-xs text-slate-500">Total Tokens</p>
          <p className="mt-1 font-mono text-lg font-bold">{ops.total_tokens.toLocaleString()}</p>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
          <p className="text-xs text-slate-500">Estimated API Cost</p>
          <p className="mt-1 font-mono text-lg font-bold">{formatCost(ops.estimated_cost_usd)}</p>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
          <p className="text-xs text-slate-500">Failed Queries</p>
          <p className="mt-1 font-mono text-lg font-bold text-rose-700">
            {data.kpis.failed_queries}
          </p>
        </div>
      </div>

      {/* Charts */}
      <div className="grid gap-5 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <h3 className="text-sm font-bold text-slate-900 mb-3 flex items-center gap-2">
            <BarChart3 className="h-4 w-4 text-teal-700" /> Query Volume &amp; Latency Over Time
          </h3>
          {data.time_series.length === 0 ? (
            <p className="py-16 text-center text-xs text-slate-500">
              Execute queries to populate daily latency and volume charts.
            </p>
          ) : (
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={data.time_series}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="date" tick={{ fontSize: 11 }} />
                  <YAxis tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Area
                    type="monotone"
                    dataKey="avg_latency_ms"
                    name="Avg Latency (ms)"
                    stroke="#0f766e"
                    fill="#ccfbf1"
                  />
                  <Area
                    type="monotone"
                    dataKey="queries"
                    name="Queries"
                    stroke="#0284c7"
                    fill="#e0f2fe"
                  />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <h3 className="text-sm font-bold text-slate-900 mb-3">Route Distribution</h3>
          {data.route_distribution.length === 0 ? (
            <p className="py-16 text-center text-xs text-slate-500">
              No completed queries yet.
            </p>
          ) : (
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={data.route_distribution}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="route" tick={{ fontSize: 11 }} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Bar dataKey="count" name="Queries" fill="#0f766e" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
      </div>

      {/* Latest Benchmark Snapshot */}
      {auto.latest_retrieval_benchmark && (
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <h3 className="text-sm font-bold text-slate-900 mb-3">
            Latest Saved Ablation Benchmark — {auto.latest_retrieval_benchmark.name} (
            {auto.latest_retrieval_benchmark.dataset_name})
          </h3>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={auto.latest_retrieval_benchmark.arms.map((a) => ({
                  arm: a.arm_name,
                  Recall: Number((a.recall_at_k * 100).toFixed(2)),
                  MRR: Number((a.mrr_at_k * 100).toFixed(2)),
                  NDCG: Number((a.ndcg_at_k * 100).toFixed(2)),
                }))}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="arm" tick={{ fontSize: 11 }} />
                <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="Recall" fill="#0f766e" radius={[4, 4, 0, 0]} />
                <Bar dataKey="MRR" fill="#d97706" radius={[4, 4, 0, 0]} />
                <Bar dataKey="NDCG" fill="#059669" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}
    </div>
  );
}
