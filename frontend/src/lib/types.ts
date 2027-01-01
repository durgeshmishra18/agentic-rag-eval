export type RetrievalMode = 'hybrid' | 'dense' | 'sparse';
export type RouteType = 'direct_rag' | 'multi_hop' | 'out_of_scope';

export interface UserProfile {
  id: string;
  email: string;
  full_name: string;
  role: string;
  created_at: string;
}

export interface AuthTokenResponse {
  access_token: string;
  token_type: string;
  expires_in: number;
  user: UserProfile;
}

export interface CollectionItem {
  id: string;
  name: string;
  description: string;
  document_count: number;
  chunk_count: number;
  created_at: string;
}

export interface DocumentSummary {
  id: string | null;
  doc_id: string;
  source: string;
  filename: string | null;
  title: string;
  file_type: string;
  file_size_bytes: number;
  content_hash: string;
  tags: string[];
  collection_id: string | null;
  collection_name: string | null;
  chunk_size_tokens: number;
  chunk_overlap_tokens: number;
  chunk_count: number;
  status: 'processing' | 'indexed' | 'failed' | string;
  error_message: string | null;
  created_at: string | null;
  updated_at: string | null;
}

export interface IngestResponse {
  id: string | null;
  doc_id: string;
  source: string;
  title: string;
  file_type: string;
  chunk_count: number;
  content_hash: string;
  replaced_existing: boolean;
  duplicate_content: boolean;
  status: string;
  collection_id: string | null;
  chunk_size_tokens: number;
  chunk_overlap_tokens: number;
  latency_ms: number;
  chunk_ids: string[];
}

export interface DocumentChunkItem {
  chunk_id: string;
  chunk_index: number;
  section: string;
  page_number: number | null;
  token_count: number;
  text: string;
  metadata: Record<string, unknown>;
}

export interface RetrievedChunk {
  chunk_id: string;
  doc_id: string;
  source: string;
  title: string;
  file_type: string;
  section: string;
  page_number: number | null;
  chunk_index: number;
  text: string;
  retrieval_score: number;
  rerank_score: number | null;
  rank: number;
  metadata: Record<string, unknown>;
}

export interface CitationClaim {
  claim_text: string;
  chunk_id: string;
  exact_quote: string;
  verified: boolean;
  verification_method: 'exact_substring' | 'normalized_substring' | 'fuzzy_match' | 'rejected';
  match_score: number;
  source: string;
  section: string;
  page_number: number | null;
  reason: string;
}

export interface VerificationReport {
  total_claims: number;
  verified_claims: number;
  rejected_claims: number;
  accuracy: number;
  all_verified: boolean;
  claims: CitationClaim[];
}

export interface TraceStep {
  node: string;
  summary: string;
  latency_ms: number;
  metadata?: Record<string, unknown>;
}

export interface UsageBreakdownItem {
  step: string;
  provider: string;
  model: string;
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  latency_ms: number;
  estimated_cost_usd: number;
}

export interface UsageSummary {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  estimated_cost_usd: number;
  llm_calls: number;
  breakdown: UsageBreakdownItem[];
}

export interface QueryResponse {
  id: string | null;
  conversation_id: string | null;
  query: string;
  answer: string;
  refused: boolean;
  refusal_reason: string;
  route: RouteType;
  is_multi_hop: boolean;
  sub_queries: string[];
  rewrite_count: number;
  rewritten_queries: string[];
  relevance_score: number;
  confidence: number;
  citations: CitationClaim[];
  verification: VerificationReport;
  usage: UsageSummary;
  retrieval_latency_ms: number;
  total_latency_ms: number;
  trace_id: string | null;
  trace: TraceStep[];
  retrieved_chunks: RetrievedChunk[] | null;
}

export interface QueryHistoryItem extends QueryResponse {
  id: string;
  retrieval_mode: RetrievalMode;
  use_reranker: boolean;
  top_k: number;
  status: string;
  error_message: string | null;
  human_rating: number | null;
  human_faithfulness: number | null;
  human_answer_relevance: number | null;
  human_notes: string | null;
  created_at: string;
}

export interface ConversationSummary {
  id: string;
  title: string;
  collection_id: string | null;
  message_count: number;
  created_at: string;
  updated_at: string;
}

export interface ConversationDetail extends ConversationSummary {
  messages: QueryHistoryItem[];
}

export interface PublicSystemConfig {
  app_name: string;
  environment: string;
  llm_provider: string;
  llm_model: string;
  llm_key_configured: boolean;
  qdrant_mode: string;
  dense_embedding_model: string;
  sparse_embedding_model: string;
  reranker_enabled: boolean;
  reranker_model: string;
  supported_extensions: string[];
  max_upload_mb: number;
  default_chunk_size_tokens: number;
  default_chunk_overlap_tokens: number;
  max_rewrite_retries: number;
  otel_enabled: boolean;
}

export interface HealthResponse {
  status: string;
  service: string;
  version: string;
  environment: string;
  qdrant_ok: boolean;
  collection: {
    exists: boolean;
    collection?: string;
    points_count?: number;
    status?: string;
  };
  llm_provider: string;
  llm_model: string;
  reranker_enabled: boolean;
  reranker_model: string;
}

export interface ExperimentDataset {
  name: string;
  total_queries: number;
  answerable_queries: number;
  unanswerable_queries: number;
}

export interface ExperimentArmResult {
  arm_name: string;
  mode: RetrievalMode;
  use_reranker: boolean;
  queries_count: number;
  hit_rate_at_k: number;
  recall_at_k: number;
  precision_at_k: number;
  mrr_at_k: number;
  ndcg_at_k: number;
  avg_latency_ms: number;
  p95_latency_ms: number;
  avg_embed_ms: number;
  avg_search_ms: number;
  avg_rerank_ms: number;
  per_query_results: Array<{
    id: string;
    query: string;
    expected_sources: string[];
    retrieved_sources: string[];
    hit: number;
    recall: number;
    precision: number;
    mrr: number;
    ndcg: number;
    latency_ms: number;
  }>;
}

export interface EvaluationExperiment {
  id: string;
  name: string;
  dataset_name: string;
  docs_scope: string;
  top_k: number;
  include_reranker: boolean;
  queries_evaluated: number;
  status: string;
  error_message: string | null;
  config: Record<string, unknown>;
  created_at: string;
  completed_at: string | null;
  arms: ExperimentArmResult[];
}

export interface AnalyticsOverview {
  kpis: {
    total_documents: number;
    indexed_documents: number;
    failed_documents: number;
    total_chunks: number;
    total_queries: number;
    completed_queries: number;
    failed_queries: number;
    total_experiments: number;
  };
  automated_metrics: {
    citation_accuracy: number | null;
    verified_claims: number;
    rejected_claims: number;
    refusal_count: number;
    refusal_rate: number;
    multi_hop_count: number;
    total_rewrites: number;
    avg_relevance_score: number | null;
    latest_retrieval_benchmark: {
      id: string;
      name: string;
      dataset_name: string;
      top_k: number;
      queries_evaluated: number;
      arms: Array<{
        arm_name: string;
        hit_rate_at_k: number;
        recall_at_k: number;
        precision_at_k: number;
        mrr_at_k: number;
        ndcg_at_k: number;
        avg_latency_ms: number;
        p95_latency_ms: number;
      }>;
    } | null;
  };
  manual_metrics: {
    rated_queries: number;
    thumbs_up: number;
    thumbs_down: number;
    approval_rate: number | null;
    avg_human_faithfulness: number | null;
    avg_human_answer_relevance: number | null;
  };
  operational_metrics: {
    avg_latency_ms: number;
    p50_latency_ms: number;
    p95_latency_ms: number;
    avg_retrieval_latency_ms: number;
    prompt_tokens: number;
    completion_tokens: number;
    total_tokens: number;
    estimated_cost_usd: number;
  };
  route_distribution: Array<{ route: string; count: number }>;
  mode_distribution: Array<{ mode: string; count: number }>;
  time_series: Array<{
    date: string;
    queries: number;
    tokens: number;
    cost_usd: number;
    avg_latency_ms: number;
    refusals: number;
  }>;
  recent_queries: Array<{
    id: string;
    query: string;
    route: string;
    refused: boolean;
    citation_accuracy: number;
    total_latency_ms: number;
    total_tokens: number;
    status: string;
    created_at: string;
  }>;
  recent_documents: Array<{
    id: string;
    doc_id: string;
    filename: string;
    file_type: string;
    chunk_count: number;
    status: string;
    created_at: string;
  }>;
}
