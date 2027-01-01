import { useCallback, useEffect, useState, type FormEvent } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  FlaskConical,
  Loader2,
  Play,
  Trash2,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api, ApiError } from '../lib/api';
import type { EvaluationExperiment, ExperimentDataset } from '../lib/types';
import { formatDateTime, formatLatency, formatPct } from '../lib/utils';
import { StatusBadge } from '../components/StatusBadge';

export function ExperimentsPage() {
  const [datasets, setDatasets] = useState<ExperimentDataset[]>([]);
  const [experiments, setExperiments] = useState<EvaluationExperiment[]>([]);
  const [selected, setSelected] = useState<EvaluationExperiment | null>(null);

  const [name, setName] = useState('Hybrid Ablation Study');
  const [datasetName, setDatasetName] = useState('smoke_v1.jsonl');
  const [topK, setTopK] = useState(5);
  const [includeReranker, setIncludeReranker] = useState(false);
  const [maxQueries, setMaxQueries] = useState<string>('');

  const [loading, setLoading] = useState(true);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const loadAll = useCallback(async (selectId?: string) => {
    try {
      const [ds, exps] = await Promise.all([api.listDatasets(), api.listExperiments()]);
      setDatasets(ds);
      setExperiments(exps);
      const targetId = selectId || exps[0]?.id;
      if (targetId) {
        const detail = await api.getExperiment(targetId);
        setSelected(detail);
      } else {
        setSelected(null);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load experiments.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  const handleSelect = async (id: string) => {
    setError(null);
    try {
      const detail = await api.getExperiment(id);
      setSelected(detail);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Failed to load experiment details.');
    }
  };

  const handleRun = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    setNotice(null);
    setRunning(true);
    try {
      const res = await api.runExperiment({
        name: name.trim() || 'Ablation Experiment',
        dataset_name: datasetName,
        top_k: topK,
        include_reranker: includeReranker,
        max_queries: maxQueries ? Number(maxQueries) : null,
      });
      setNotice(
        `Completed "${res.name}" across ${res.arms.length} retrieval arms on ${res.queries_evaluated} queries.`
      );
      await loadAll(res.id);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Experiment run failed.');
    } finally {
      setRunning(false);
    }
  };

  const handleDelete = async (id: string) => {
    setError(null);
    try {
      await api.deleteExperiment(id);
      await loadAll();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Failed to delete experiment.');
    }
  };

  const qualityChartData =
    selected?.arms.map((a) => ({
      arm: a.arm_name,
      Recall: Number((a.recall_at_k * 100).toFixed(2)),
      Precision: Number((a.precision_at_k * 100).toFixed(2)),
      MRR: Number((a.mrr_at_k * 100).toFixed(2)),
      NDCG: Number((a.ndcg_at_k * 100).toFixed(2)),
    })) || [];

  const latencyChartData =
    selected?.arms.map((a) => ({
      arm: a.arm_name,
      Avg_ms: Number(a.avg_latency_ms.toFixed(1)),
      P95_ms: Number(a.p95_latency_ms.toFixed(1)),
    })) || [];

  return (
    <div className="space-y-6 animate-fade-up">
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-slate-900">
          RAG Experimentation Lab
        </h1>
        <p className="text-sm text-slate-600">
          Run reproducible ablation benchmarks comparing Dense, Sparse BM25, Hybrid RRF, and
          Hybrid + Cross-Encoder Reranking on the exact same dataset. All metrics are computed live
          against Qdrant.
        </p>
      </div>

      {error && (
        <div role="alert" className="flex items-start gap-2 rounded-xl border border-rose-200 bg-rose-50 p-3.5 text-sm text-rose-800">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}
      {notice && (
        <div className="flex items-start gap-2 rounded-xl border border-emerald-200 bg-emerald-50 p-3.5 text-sm text-emerald-800">
          <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0" />
          <span>{notice}</span>
        </div>
      )}

      {/* Run configuration form */}
      <form
        onSubmit={handleRun}
        className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs space-y-4"
      >
        <div className="flex items-center gap-2 text-sm font-bold text-slate-900">
          <FlaskConical className="h-4 w-4 text-teal-700" /> Run New Ablation Experiment
        </div>

        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-5">
          <div className="lg:col-span-2">
            <label htmlFor="exp-name" className="block text-xs font-semibold text-slate-700 mb-1">
              Experiment name
            </label>
            <input
              id="exp-name"
              type="text"
              required
              value={name}
              onChange={(e) => setName(e.target.value)}
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm outline-none focus:border-teal-600"
            />
          </div>

          <div>
            <label htmlFor="exp-dataset" className="block text-xs font-semibold text-slate-700 mb-1">
              Dataset
            </label>
            <select
              id="exp-dataset"
              value={datasetName}
              onChange={(e) => setDatasetName(e.target.value)}
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm"
            >
              {datasets.map((d) => (
                <option key={d.name} value={d.name}>
                  {d.name} ({d.answerable_queries} ans)
                </option>
              ))}
            </select>
          </div>

          <div>
            <label htmlFor="exp-topk" className="block text-xs font-semibold text-slate-700 mb-1">
              Top-K
            </label>
            <input
              id="exp-topk"
              type="number"
              min={1}
              max={20}
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
              className="w-full rounded-lg border border-slate-300 px-3 py-2 font-mono text-sm"
            />
          </div>

          <div>
            <label htmlFor="exp-limit" className="block text-xs font-semibold text-slate-700 mb-1">
              Max queries (optional)
            </label>
            <input
              id="exp-limit"
              type="number"
              min={1}
              max={200}
              placeholder="All"
              value={maxQueries}
              onChange={(e) => setMaxQueries(e.target.value)}
              className="w-full rounded-lg border border-slate-300 px-3 py-2 font-mono text-sm"
            />
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
          <label className="flex items-center gap-2 text-xs text-slate-700 cursor-pointer">
            <input
              type="checkbox"
              checked={includeReranker}
              onChange={(e) => setIncludeReranker(e.target.checked)}
              className="rounded border-slate-300 text-teal-700"
            />
            <span>
              Include 4th arm: <code className="font-mono">hybrid_rrf_rerank</code> (slower on CPU / downloads BGE reranker on first run)
            </span>
          </label>

          <button
            type="submit"
            disabled={running}
            className="inline-flex items-center gap-2 rounded-lg bg-teal-700 px-4 py-2 text-sm font-semibold text-white hover:bg-teal-800 disabled:opacity-60"
          >
            {running ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
            {running ? 'Running Benchmark...' : 'Run Experiment'}
          </button>
        </div>
      </form>

      {loading ? (
        <div className="flex h-40 items-center justify-center text-slate-500">
          <Loader2 className="mr-2 h-5 w-5 animate-spin text-teal-700" />
          Loading saved experiments...
        </div>
      ) : (
        <div className="grid gap-5 lg:grid-cols-12">
          {/* Saved experiments list */}
          <aside className="lg:col-span-3 rounded-xl border border-slate-200 bg-white overflow-hidden shadow-xs">
            <div className="border-b border-slate-200 px-4 py-3 text-xs font-bold uppercase tracking-wide text-slate-500">
              Saved Runs ({experiments.length})
            </div>
            <div className="divide-y divide-slate-100 max-h-[600px] overflow-y-auto">
              {experiments.length === 0 ? (
                <p className="p-4 text-xs text-slate-500">No experiments run yet.</p>
              ) : (
                experiments.map((exp) => (
                  <div
                    key={exp.id}
                    className={`flex items-start justify-between gap-2 px-4 py-3 ${
                      selected?.id === exp.id ? 'bg-teal-50/80' : 'hover:bg-slate-50'
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() => handleSelect(exp.id)}
                      className="text-left min-w-0 flex-1"
                    >
                      <p className="text-sm font-semibold text-slate-900 truncate">{exp.name}</p>
                      <p className="text-[11px] text-slate-500 mt-0.5">
                        {exp.dataset_name} · K={exp.top_k} · {exp.queries_evaluated}q
                      </p>
                      <p className="text-[11px] text-slate-400">{formatDateTime(exp.created_at)}</p>
                    </button>
                    <button
                      type="button"
                      aria-label={`Delete experiment ${exp.name}`}
                      onClick={() => handleDelete(exp.id)}
                      className="rounded p-1 text-slate-400 hover:bg-rose-50 hover:text-rose-700"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                ))
              )}
            </div>
          </aside>

          {/* Comparative charts & table */}
          <section className="lg:col-span-9 space-y-5">
            {!selected ? (
              <div className="rounded-xl border border-slate-200 bg-white p-10 text-center text-sm text-slate-500 shadow-xs">
                Run your first ablation experiment above to visualize real comparative metrics.
              </div>
            ) : (
              <>
                <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <h2 className="text-lg font-bold text-slate-900">{selected.name}</h2>
                      <p className="text-xs text-slate-500">
                        Dataset: <code>{selected.dataset_name}</code> · {selected.queries_evaluated}{' '}
                        answerable queries · Top-{selected.top_k} · Corpus: built-in technical docs
                      </p>
                    </div>
                    <StatusBadge tone={selected.status === 'completed' ? 'emerald' : 'rose'}>
                      {selected.status}
                    </StatusBadge>
                  </div>

                  {/* Comparative Metrics Table */}
                  <div className="overflow-x-auto rounded-lg border border-slate-200">
                    <table className="w-full text-left text-xs">
                      <thead className="border-b border-slate-200 bg-slate-50 text-slate-600">
                        <tr>
                          <th className="px-3.5 py-2.5 font-semibold">Retrieval Arm</th>
                          <th className="px-3 py-2.5 font-semibold text-right">Hit@{selected.top_k}</th>
                          <th className="px-3 py-2.5 font-semibold text-right">Recall@{selected.top_k}</th>
                          <th className="px-3 py-2.5 font-semibold text-right">Precision@{selected.top_k}</th>
                          <th className="px-3 py-2.5 font-semibold text-right">MRR@{selected.top_k}</th>
                          <th className="px-3 py-2.5 font-semibold text-right">NDCG@{selected.top_k}</th>
                          <th className="px-3 py-2.5 font-semibold text-right">Avg ms</th>
                          <th className="px-3 py-2.5 font-semibold text-right">P95 ms</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100 font-mono">
                        {selected.arms.map((arm) => (
                          <tr key={arm.arm_name} className="hover:bg-slate-50">
                            <td className="px-3.5 py-2.5 font-sans font-semibold text-slate-900">
                              {arm.arm_name}
                            </td>
                            <td className="px-3 py-2.5 text-right">{formatPct(arm.hit_rate_at_k, 2)}</td>
                            <td className="px-3 py-2.5 text-right">{formatPct(arm.recall_at_k, 2)}</td>
                            <td className="px-3 py-2.5 text-right">{formatPct(arm.precision_at_k, 2)}</td>
                            <td className="px-3 py-2.5 text-right">{arm.mrr_at_k.toFixed(4)}</td>
                            <td className="px-3 py-2.5 text-right">{arm.ndcg_at_k.toFixed(4)}</td>
                            <td className="px-3 py-2.5 text-right">{formatLatency(arm.avg_latency_ms)}</td>
                            <td className="px-3 py-2.5 text-right">{formatLatency(arm.p95_latency_ms)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>

                {/* Charts */}
                <div className="grid gap-5 xl:grid-cols-2">
                  <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
                    <h3 className="text-sm font-bold text-slate-900 mb-3">
                      Retrieval Quality Comparison (%)
                    </h3>
                    <div className="h-64 w-full">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={qualityChartData}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                          <XAxis dataKey="arm" tick={{ fontSize: 11 }} />
                          <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} />
                          <Tooltip />
                          <Legend wrapperStyle={{ fontSize: 11 }} />
                          <Bar dataKey="Recall" fill="#0f766e" radius={[4, 4, 0, 0]} />
                          <Bar dataKey="Precision" fill="#0284c7" radius={[4, 4, 0, 0]} />
                          <Bar dataKey="MRR" fill="#d97706" radius={[4, 4, 0, 0]} />
                          <Bar dataKey="NDCG" fill="#059669" radius={[4, 4, 0, 0]} />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>

                  <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
                    <h3 className="text-sm font-bold text-slate-900 mb-3">
                      Retrieval Latency (ms)
                    </h3>
                    <div className="h-64 w-full">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={latencyChartData}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                          <XAxis dataKey="arm" tick={{ fontSize: 11 }} />
                          <YAxis tick={{ fontSize: 11 }} />
                          <Tooltip />
                          <Legend wrapperStyle={{ fontSize: 11 }} />
                          <Bar dataKey="Avg_ms" name="Avg ms" fill="#0f766e" radius={[4, 4, 0, 0]} />
                          <Bar dataKey="P95_ms" name="P95 ms" fill="#e11d48" radius={[4, 4, 0, 0]} />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                </div>
              </>
            )}
          </section>
        </div>
      )}
    </div>
  );
}
