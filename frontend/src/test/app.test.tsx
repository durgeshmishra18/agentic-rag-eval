import { describe, expect, it, vi, beforeEach } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import App from '../App';
import { CitationCard } from '../components/CitationCard';
import { AgentTraceView } from '../components/AgentTraceView';
import { DashboardPage } from '../pages/DashboardPage';
import { ExperimentsPage } from '../pages/ExperimentsPage';
import { AuthProvider } from '../context/AuthContext';
import { setStoredToken } from '../lib/api';

const mockUser = {
  id: 'u1',
  email: 'alice@example.com',
  full_name: 'Alice Engineer',
  role: 'user',
  created_at: '2027-01-01T10:00:00Z',
};

const mockOverview = {
  kpis: {
    total_documents: 4,
    indexed_documents: 4,
    failed_documents: 0,
    total_chunks: 42,
    total_queries: 12,
    completed_queries: 12,
    failed_queries: 0,
    total_experiments: 1,
  },
  automated_metrics: {
    citation_accuracy: 0.92,
    verified_claims: 23,
    rejected_claims: 2,
    refusal_count: 1,
    refusal_rate: 0.083,
    multi_hop_count: 3,
    total_rewrites: 2,
    avg_relevance_score: 0.84,
    latest_retrieval_benchmark: {
      id: 'exp1',
      name: 'Smoke Ablation',
      dataset_name: 'smoke_v1.jsonl',
      top_k: 5,
      queries_evaluated: 19,
      arms: [
        {
          arm_name: 'hybrid_rrf',
          hit_rate_at_k: 0.9474,
          recall_at_k: 0.9474,
          precision_at_k: 0.41,
          mrr_at_k: 0.9474,
          ndcg_at_k: 0.9474,
          avg_latency_ms: 7.2,
          p95_latency_ms: 9.7,
        },
      ],
    },
  },
  manual_metrics: {
    rated_queries: 3,
    thumbs_up: 3,
    thumbs_down: 0,
    approval_rate: 1.0,
    avg_human_faithfulness: 0.95,
    avg_human_answer_relevance: 0.9,
  },
  operational_metrics: {
    avg_latency_ms: 820,
    p50_latency_ms: 790,
    p95_latency_ms: 1450,
    avg_retrieval_latency_ms: 28,
    prompt_tokens: 4200,
    completion_tokens: 1100,
    total_tokens: 5300,
    estimated_cost_usd: 0.00129,
  },
  route_distribution: [{ route: 'direct_rag', count: 9 }],
  mode_distribution: [{ mode: 'hybrid', count: 12 }],
  time_series: [],
  recent_queries: [],
  recent_documents: [],
};

describe('Frontend components and flows', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    setStoredToken(null);
  });

  it('renders LandingPage with project heading and CTA', () => {
    render(<App />);
    expect(
      screen.getByRole('heading', { name: /Intelligent Document QA with Verifiable Agentic Retrieval/i })
    ).toBeInTheDocument();
    expect(screen.getAllByRole('link', { name: /Get Started/i }).length).toBeGreaterThan(0);
  });

  it('renders CitationCard with clear verified vs rejected distinction and expandable passage', async () => {
    const user = userEvent.setup();
    render(
      <CitationCard
        index={0}
        claim={{
          claim_text: 'Qdrant uses BGE-small embeddings.',
          chunk_id: 'doc_1_c0000',
          exact_quote: 'BAAI/bge-small-en-v1.5 produces 384-dimensional vectors.',
          verified: true,
          verification_method: 'exact_substring',
          match_score: 1.0,
          source: 'qdrant_hybrid_search.md',
          section: 'Vectors',
          page_number: 1,
          reason: 'Exact character-for-character substring verified.',
        }}
        chunk={{
          chunk_id: 'doc_1_c0000',
          doc_id: 'doc_1',
          source: 'qdrant_hybrid_search.md',
          title: 'Qdrant Hybrid Search',
          file_type: 'markdown',
          section: 'Vectors',
          page_number: 1,
          chunk_index: 0,
          text: 'BAAI/bge-small-en-v1.5 produces 384-dimensional vectors with Cosine distance.',
          retrieval_score: 0.91,
          rerank_score: 0.96,
          rank: 1,
          metadata: {},
        }}
      />
    );

    expect(screen.getByText(/Exact substring · 100%/i)).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: /Source/i }));
    expect(screen.getByText(/Full retrieved passage/i)).toBeInTheDocument();
    expect(screen.getByText(/Cosine distance/i)).toBeInTheDocument();
  });

  it('renders AgentTraceView with executed nodes, rewrite count, and token breakdown', () => {
    render(
      <AgentTraceView
        route="direct_rag"
        rewriteCount={1}
        rewrittenQueries={['Qdrant dense dimension']}
        relevanceScore={0.88}
        totalLatencyMs={420}
        steps={[
          { node: 'route', summary: 'Routed to direct_rag', latency_ms: 110 },
          { node: 'retrieve', summary: 'Retrieved 5 chunks', latency_ms: 35 },
          { node: 'grade', summary: 'Sufficient evidence', latency_ms: 120 },
          { node: 'rewrite', summary: 'Rewrite #1: Qdrant dense dimension', latency_ms: 95 },
        ]}
        usage={{
          total_tokens: 450,
          estimated_cost_usd: 0.0002,
          breakdown: [
            {
              step: 'route',
              provider: 'gemini',
              model: 'gemini-2.5-flash',
              prompt_tokens: 200,
              completion_tokens: 50,
              total_tokens: 250,
              latency_ms: 110,
              estimated_cost_usd: 0.0001,
            },
          ],
        }}
      />
    );
    expect(screen.getByText(/Rewrites: 1/i)).toBeInTheDocument();
    expect(screen.getAllByText(/Qdrant dense dimension/).length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText(/gemini-2.5-flash/i)).toBeInTheDocument();
  });

  it('renders DashboardPage KPIs from API response', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (url) => {
      const u = String(url);
      if (u.includes('/v1/analytics/overview')) {
        return new Response(JSON.stringify(mockOverview), { status: 200 });
      }
      if (u.includes('/health')) {
        return new Response(
          JSON.stringify({
            status: 'ok',
            service: 'agentic-rag-eval',
            version: '1.0.0',
            environment: 'test',
            qdrant_ok: true,
            collection: { exists: true, points_count: 42 },
            llm_provider: 'gemini',
            llm_model: 'gemini-2.5-flash',
            reranker_enabled: false,
            reranker_model: 'BAAI/bge-reranker-base',
          }),
          { status: 200 }
        );
      }
      if (u.includes('/v1/system/config')) {
        return new Response(
          JSON.stringify({
            app_name: 'agentic-rag-eval',
            environment: 'test',
            llm_provider: 'gemini',
            llm_model: 'gemini-2.5-flash',
            llm_key_configured: true,
            qdrant_mode: 'memory',
            dense_embedding_model: 'BAAI/bge-small-en-v1.5',
            sparse_embedding_model: 'Qdrant/bm25',
            reranker_enabled: false,
            reranker_model: 'BAAI/bge-reranker-base',
            supported_extensions: ['.pdf', '.md', '.txt', '.docx'],
            max_upload_mb: 25,
            default_chunk_size_tokens: 450,
            default_chunk_overlap_tokens: 80,
            max_rewrite_retries: 2,
            otel_enabled: false,
          }),
          { status: 200 }
        );
      }
      if (u.includes('/v1/auth/me')) {
        return new Response(JSON.stringify(mockUser), { status: 200 });
      }
      return new Response('{}', { status: 404 });
    });

    render(
      <MemoryRouter>
        <AuthProvider>
          <DashboardPage />
        </AuthProvider>
      </MemoryRouter>
    );

    await waitFor(() => expect(screen.getByText('42')).toBeInTheDocument());
    expect(screen.getByText('92.0%')).toBeInTheDocument();
    expect(screen.getByText(/Qdrant: Healthy/i)).toBeInTheDocument();
  });

  it('handles API errors gracefully on ExperimentsPage', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(
      async () => new Response(JSON.stringify({ detail: 'Backend unreachable' }), { status: 500 })
    );
    render(
      <MemoryRouter>
        <ExperimentsPage />
      </MemoryRouter>
    );
    await waitFor(() => expect(screen.getByRole('alert')).toHaveTextContent('Backend unreachable'));
  });
});
