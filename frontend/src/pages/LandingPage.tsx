import { Link } from 'react-router-dom';
import {
  Activity,
  ArrowRight,
  CheckCircle2,
  Database,
  FileSearch,
  FlaskConical,
  GitBranch,
  Layers,
  ShieldCheck,
} from 'lucide-react';
import { useAuth } from '../context/AuthContext';

const capabilities = [
  {
    icon: FileSearch,
    title: 'Hybrid Retrieval & Reranking',
    description:
      'Combines BGE dense semantic embeddings and BM25 IDF sparse vectors in Qdrant via Reciprocal Rank Fusion, optionally refined by a cross-encoder reranker.',
  },
  {
    icon: GitBranch,
    title: 'Corrective LangGraph Agent',
    description:
      'Routes single-hop, multi-hop, and out-of-scope queries explicitly. Grades retrieved context and rewrites failing queries with bounded retries.',
  },
  {
    icon: ShieldCheck,
    title: 'Deterministic Claim Verification',
    description:
      'Zero-LLM 3-tier verifier checks every generated factual claim against verbatim retrieved passages using exact, normalized, and fuzzy matching.',
  },
  {
    icon: FlaskConical,
    title: 'Ablation Experimentation Lab',
    description:
      'Compare dense-only, sparse BM25, hybrid RRF, and hybrid + reranking on identical datasets using Recall@K, Precision@K, MRR, NDCG, and latency.',
  },
];

const pipelineSteps = [
  'Query Router',
  'Hybrid Retrieval (Dense + BM25 + RRF)',
  'Relevance Grading',
  'CRAG Query Rewrite Loop',
  'Context-Grounded Generation',
  'Claim-Level Verification / Refusal',
];

const stack = [
  'FastAPI',
  'LangGraph',
  'Qdrant Vector DB',
  'FastEmbed (BGE + BM25)',
  'Cross-Encoder Reranker',
  'SQLAlchemy + SQLite / PostgreSQL',
  'React + TypeScript + Vite',
  'Tailwind CSS + Recharts',
  'OpenTelemetry + Phoenix',
  'Docker Compose',
];

export function LandingPage() {
  const { user } = useAuth();

  return (
    <div className="min-h-screen bg-white text-slate-900">
      {/* Top Navbar */}
      <header className="sticky top-0 z-20 border-b border-slate-200 bg-white/95 backdrop-blur">
        <div className="mx-auto flex h-16 max-w-6xl items-center justify-between px-4 sm:px-6">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-teal-700 text-white">
              <Activity className="h-4.5 w-4.5" />
            </div>
            <span className="text-sm font-bold tracking-tight">Evaluated Agentic RAG</span>
          </div>
          <div className="flex items-center gap-3">
            {user ? (
              <Link
                to="/app"
                className="inline-flex items-center gap-1.5 rounded-lg bg-teal-700 px-4 py-2 text-sm font-semibold text-white hover:bg-teal-800 transition-colors"
              >
                Open Platform <ArrowRight className="h-4 w-4" />
              </Link>
            ) : (
              <>
                <Link
                  to="/login"
                  className="text-sm font-medium text-slate-600 hover:text-slate-900 px-3 py-2"
                >
                  Sign in
                </Link>
                <Link
                  to="/register"
                  className="inline-flex items-center gap-1.5 rounded-lg bg-teal-700 px-4 py-2 text-sm font-semibold text-white hover:bg-teal-800 transition-colors"
                >
                  Get Started <ArrowRight className="h-4 w-4" />
                </Link>
              </>
            )}
          </div>
        </div>
      </header>

      {/* Hero */}
      <section className="mx-auto max-w-6xl px-4 py-16 sm:px-6 sm:py-24">
        <div className="max-w-3xl">
          <p className="text-xs font-semibold uppercase tracking-widest text-teal-700 mb-3">
            Final-Year Computer Engineering Project
          </p>
          <h1 className="text-4xl font-extrabold tracking-tight text-slate-950 sm:text-5xl leading-[1.12]">
            Intelligent Document QA with Verifiable Agentic Retrieval
          </h1>
          <p className="mt-5 text-lg text-slate-600 leading-relaxed">
            An end-to-end Corrective RAG platform that combines hybrid vector and lexical search,
            explicit LangGraph orchestration, deterministic claim-level citation verification, and
            reproducible retrieval ablation benchmarking.
          </p>
          <div className="mt-8 flex flex-wrap items-center gap-3">
            <Link
              to={user ? '/app' : '/register'}
              className="inline-flex items-center gap-2 rounded-lg bg-teal-700 px-5 py-3 text-sm font-semibold text-white hover:bg-teal-800 transition-colors"
            >
              Get Started <ArrowRight className="h-4 w-4" />
            </Link>
            <a
              href="#architecture"
              className="inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-5 py-3 text-sm font-semibold text-slate-800 hover:bg-slate-50 transition-colors"
            >
              How Agentic RAG Works
            </a>
          </div>
        </div>
      </section>

      {/* Capabilities */}
      <section className="border-t border-slate-200 bg-slate-50 py-16 sm:py-20">
        <div className="mx-auto max-w-6xl px-4 sm:px-6">
          <div className="max-w-2xl mb-10">
            <h2 className="text-2xl font-bold tracking-tight text-slate-900 sm:text-3xl">
              Core Engineering Capabilities
            </h2>
            <p className="mt-2 text-slate-600">
              Built to be measurable, auditable, and resistant to ungrounded generation.
            </p>
          </div>
          <div className="grid gap-5 sm:grid-cols-2">
            {capabilities.map(({ icon: Icon, title, description }) => (
              <div
                key={title}
                className="rounded-xl border border-slate-200 bg-white p-6 shadow-xs"
              >
                <div className="mb-3 flex h-10 w-10 items-center justify-center rounded-lg bg-teal-50 text-teal-700">
                  <Icon className="h-5 w-5" />
                </div>
                <h3 className="text-base font-bold text-slate-900">{title}</h3>
                <p className="mt-2 text-sm text-slate-600 leading-relaxed">{description}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Agentic RAG Workflow Explanation */}
      <section id="architecture" className="border-t border-slate-200 py-16 sm:py-20">
        <div className="mx-auto max-w-6xl px-4 sm:px-6">
          <div className="grid gap-10 lg:grid-cols-2 lg:items-center">
            <div>
              <h2 className="text-2xl font-bold tracking-tight text-slate-900 sm:text-3xl">
                Why Agentic RAG Instead of Naive Search?
              </h2>
              <p className="mt-3 text-slate-600 leading-relaxed">
                Standard RAG retrieves once and trusts the output blindly. Our LangGraph state
                machine actively evaluates retrieved evidence, decomposes multi-hop questions,
                rewrites weak queries up to a configured retry cap, and refuses to answer when
                evidence cannot pass deterministic quote verification.
              </p>
              <div className="mt-6 space-y-2.5 text-sm text-slate-700">
                <div className="flex items-center gap-2.5">
                  <CheckCircle2 className="h-4 w-4 text-emerald-600 shrink-0" />
                  <span>Full user-scoped isolation across SQL and Qdrant vectors</span>
                </div>
                <div className="flex items-center gap-2.5">
                  <CheckCircle2 className="h-4 w-4 text-emerald-600 shrink-0" />
                  <span>Live Server-Sent Events streaming real graph node transitions</span>
                </div>
                <div className="flex items-center gap-2.5">
                  <CheckCircle2 className="h-4 w-4 text-emerald-600 shrink-0" />
                  <span>Clear separation of automated metrics and manual human ratings</span>
                </div>
              </div>
            </div>

            <div className="rounded-xl border border-slate-200 bg-slate-50 p-6">
              <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wide text-slate-500 mb-4">
                <Layers className="h-4 w-4" /> LangGraph Execution Pipeline
              </div>
              <ol className="space-y-2.5">
                {pipelineSteps.map((step, i) => (
                  <li
                    key={step}
                    className="flex items-center gap-3 rounded-lg border border-slate-200 bg-white px-4 py-3 text-sm font-medium text-slate-800"
                  >
                    <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-teal-50 font-mono text-xs font-bold text-teal-800">
                      {i + 1}
                    </span>
                    {step}
                  </li>
                ))}
              </ol>
            </div>
          </div>
        </div>
      </section>

      {/* Tech Stack */}
      <section className="border-t border-slate-200 bg-slate-50 py-14">
        <div className="mx-auto max-w-6xl px-4 sm:px-6">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wide text-slate-500 mb-4">
            <Database className="h-4 w-4" /> Technology Stack
          </div>
          <div className="flex flex-wrap gap-2.5">
            {stack.map((tech) => (
              <span
                key={tech}
                className="rounded-lg border border-slate-200 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700"
              >
                {tech}
              </span>
            ))}
          </div>
        </div>
      </section>

      {/* Footer */}
      <footer className="border-t border-slate-200 bg-white py-8">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-4 px-4 sm:px-6 text-xs text-slate-500">
          <span>Evaluated Agentic RAG — Intelligent Document QA &amp; Evaluation Platform</span>
          <a
            href="https://github.com/durgeshmishra18/agentic-rag-eval"
            target="_blank"
            rel="noreferrer"
            className="font-medium text-teal-700 hover:underline"
          >
            GitHub Repository
          </a>
        </div>
      </footer>
    </div>
  );
}
