import {
  ArrowRight,
  CheckCircle2,
  Clock,
  Cpu,
  RefreshCw,
  Search,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  GitFork,
  Ban,
} from 'lucide-react';
import type { TraceStep } from '../lib/types';
import { formatCost, formatLatency } from '../lib/utils';
import { StatusBadge } from './StatusBadge';

const PIPELINE_NODES = [
  { id: 'route', label: 'Route', icon: GitFork },
  { id: 'retrieve', label: 'Retrieve', icon: Search },
  { id: 'grade', label: 'Grade', icon: CheckCircle2 },
  { id: 'rewrite', label: 'Rewrite', icon: RefreshCw },
  { id: 'generate', label: 'Generate', icon: Sparkles },
  { id: 'verify', label: 'Verify', icon: ShieldCheck },
  { id: 'refuse', label: 'Refuse', icon: Ban },
] as const;

export function AgentTraceView({
  steps,
  route,
  refused,
  refusalReason,
  rewriteCount = 0,
  rewrittenQueries = [],
  subQueries = [],
  relevanceScore,
  totalLatencyMs,
  usage,
  live = false,
}: {
  steps: TraceStep[];
  route?: string;
  refused?: boolean;
  refusalReason?: string;
  rewriteCount?: number;
  rewrittenQueries?: string[];
  subQueries?: string[];
  relevanceScore?: number;
  totalLatencyMs?: number;
  usage?: {
    prompt_tokens?: number;
    completion_tokens?: number;
    total_tokens?: number;
    estimated_cost_usd?: number;
    llm_calls?: number;
    breakdown?: Array<{
      step: string;
      provider: string;
      model: string;
      prompt_tokens: number;
      completion_tokens: number;
      total_tokens: number;
      latency_ms: number;
      estimated_cost_usd: number;
    }>;
  };
  live?: boolean;
}) {
  const executedSet = new Set(steps.map((s) => s.node));
  const nodeCounts = steps.reduce<Record<string, number>>((acc, s) => {
    acc[s.node] = (acc[s.node] || 0) + 1;
    return acc;
  }, {});

  return (
    <div className="space-y-5">
      {/* Execution summary strip */}
      <div className="flex flex-wrap items-center gap-2">
        {live && <StatusBadge tone="sky">Streaming live...</StatusBadge>}
        {route && <StatusBadge tone="teal">Route: {route}</StatusBadge>}
        {typeof relevanceScore === 'number' && relevanceScore > 0 && (
          <StatusBadge tone={relevanceScore >= 0.45 ? 'emerald' : 'amber'}>
            Relevance: {relevanceScore.toFixed(2)}
          </StatusBadge>
        )}
        <StatusBadge tone={rewriteCount > 0 ? 'amber' : 'neutral'}>
          Rewrites: {rewriteCount}
        </StatusBadge>
        {typeof totalLatencyMs === 'number' && totalLatencyMs > 0 && (
          <StatusBadge tone="neutral">
            <Clock className="h-3 w-3" /> {formatLatency(totalLatencyMs)}
          </StatusBadge>
        )}
        {refused && (
          <StatusBadge tone="rose">
            <ShieldAlert className="h-3 w-3" /> Calibrated refusal
          </StatusBadge>
        )}
      </div>

      {/* Visual node graph */}
      <div className="overflow-x-auto rounded-xl border border-slate-200 bg-slate-50/70 p-4">
        <div className="flex items-center gap-2 min-w-max">
          {PIPELINE_NODES.map((node, idx) => {
            const Icon = node.icon;
            const ran = executedSet.has(node.id);
            const count = nodeCounts[node.id] || 0;
            const isRefuse = node.id === 'refuse' && ran;
            const isRewrite = node.id === 'rewrite' && ran;
            return (
              <div key={node.id} className="flex items-center gap-2">
                <div
                  className={`flex items-center gap-2 rounded-lg border px-3 py-2 text-xs font-semibold transition-colors ${
                    isRefuse
                      ? 'border-rose-300 bg-rose-50 text-rose-800'
                      : isRewrite
                      ? 'border-amber-300 bg-amber-50 text-amber-800'
                      : ran
                      ? 'border-teal-300 bg-white text-teal-900 shadow-xs'
                      : 'border-slate-200 bg-slate-100/70 text-slate-400'
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  <span>{node.label}</span>
                  {count > 1 && (
                    <span className="rounded bg-amber-200/80 px-1.5 py-0.5 font-mono text-[10px] text-amber-900">
                      ×{count}
                    </span>
                  )}
                </div>
                {idx < PIPELINE_NODES.length - 1 && (
                  <ArrowRight className="h-3.5 w-3.5 text-slate-300 shrink-0" />
                )}
              </div>
            );
          })}
        </div>
      </div>

      {/* Multi-hop sub-queries & rewritten queries */}
      {(subQueries.length > 0 || rewrittenQueries.length > 0) && (
        <div className="grid gap-3 md:grid-cols-2">
          {subQueries.length > 0 && (
            <div className="rounded-lg border border-sky-200 bg-sky-50/50 p-3">
              <p className="text-xs font-semibold text-sky-900 mb-1.5">
                Multi-Hop Sub-Queries
              </p>
              <ul className="space-y-1 text-xs text-sky-800 list-disc list-inside">
                {subQueries.map((sq, i) => (
                  <li key={i}>{sq}</li>
                ))}
              </ul>
            </div>
          )}
          {rewrittenQueries.length > 0 && (
            <div className="rounded-lg border border-amber-200 bg-amber-50/50 p-3">
              <p className="text-xs font-semibold text-amber-900 mb-1.5">
                CRAG Rewritten Queries
              </p>
              <ol className="space-y-1 text-xs text-amber-800 list-decimal list-inside">
                {rewrittenQueries.map((rq, i) => (
                  <li key={i}>{rq}</li>
                ))}
              </ol>
            </div>
          )}
        </div>
      )}

      {refused && refusalReason && (
        <div className="rounded-lg border border-rose-200 bg-rose-50/60 p-3 text-xs text-rose-800">
          <span className="font-semibold">Refusal reason:</span> {refusalReason}
        </div>
      )}

      {/* Chronological execution timeline */}
      <div className="space-y-2">
        <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">
          Execution timeline ({steps.length} step{steps.length === 1 ? '' : 's'})
        </p>
        {steps.length === 0 ? (
          <p className="text-xs text-slate-500">No execution trace steps recorded.</p>
        ) : (
          <div className="divide-y divide-slate-100 rounded-xl border border-slate-200 bg-white">
            {steps.map((step, i) => (
              <div key={`${step.node}-${i}`} className="p-3.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <span className="flex h-5 w-5 items-center justify-center rounded-full bg-slate-100 font-mono text-[10px] font-semibold text-slate-600">
                      {i + 1}
                    </span>
                    <span className="font-mono text-xs font-semibold text-teal-800">
                      {step.node}
                    </span>
                  </div>
                  <span className="font-mono text-xs text-slate-500">
                    {formatLatency(step.latency_ms)}
                  </span>
                </div>
                <p className="mt-1.5 pl-7 text-xs text-slate-700 leading-relaxed">
                  {step.summary}
                </p>
                {step.metadata && Object.keys(step.metadata).length > 0 && (
                  <pre className="mt-2 ml-7 overflow-x-auto rounded-md bg-slate-50 border border-slate-100 p-2 font-mono text-[11px] text-slate-600">
                    {JSON.stringify(step.metadata, null, 2)}
                  </pre>
                )}
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Token & cost breakdown per LLM call */}
      {usage?.breakdown && usage.breakdown.length > 0 && (
        <div className="space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <p className="text-xs font-semibold uppercase tracking-wide text-slate-500 flex items-center gap-1.5">
              <Cpu className="h-3.5 w-3.5" /> LLM Token &amp; Cost Breakdown
            </p>
            <span className="font-mono text-xs text-slate-600">
              Total: {usage.total_tokens ?? 0} tok · {formatCost(usage.estimated_cost_usd ?? 0)}
            </span>
          </div>
          <div className="overflow-x-auto rounded-xl border border-slate-200 bg-white">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-200 bg-slate-50 text-slate-500">
                <tr>
                  <th className="px-3 py-2 font-medium">Step</th>
                  <th className="px-3 py-2 font-medium">Provider / Model</th>
                  <th className="px-3 py-2 font-medium text-right">Prompt</th>
                  <th className="px-3 py-2 font-medium text-right">Completion</th>
                  <th className="px-3 py-2 font-medium text-right">Latency</th>
                  <th className="px-3 py-2 font-medium text-right">Est. Cost</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {usage.breakdown.map((row, idx) => (
                  <tr key={idx}>
                    <td className="px-3 py-2 font-mono font-medium text-slate-800">{row.step}</td>
                    <td className="px-3 py-2 text-slate-600">
                      {row.provider} / <span className="font-mono">{row.model}</span>
                    </td>
                    <td className="px-3 py-2 text-right font-mono text-slate-700">{row.prompt_tokens}</td>
                    <td className="px-3 py-2 text-right font-mono text-slate-700">{row.completion_tokens}</td>
                    <td className="px-3 py-2 text-right font-mono text-slate-700">{formatLatency(row.latency_ms)}</td>
                    <td className="px-3 py-2 text-right font-mono text-slate-700">{formatCost(row.estimated_cost_usd)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
