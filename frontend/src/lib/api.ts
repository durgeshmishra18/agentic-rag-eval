import type {
  AnalyticsOverview,
  AuthTokenResponse,
  CollectionItem,
  ConversationDetail,
  ConversationSummary,
  DocumentChunkItem,
  DocumentSummary,
  EvaluationExperiment,
  ExperimentDataset,
  HealthResponse,
  IngestResponse,
  PublicSystemConfig,
  QueryHistoryItem,
  QueryResponse,
  RetrievalMode,
  TraceStep,
  UserProfile,
} from './types';

const TOKEN_STORAGE_KEY = 'agentic_rag_token';
const API_BASE = (import.meta.env.VITE_API_BASE_URL ?? '').replace(/\/$/, '');

export function getStoredToken(): string | null {
  try {
    return localStorage.getItem(TOKEN_STORAGE_KEY);
  } catch {
    return null;
  }
}

export function setStoredToken(token: string | null): void {
  try {
    if (token) localStorage.setItem(TOKEN_STORAGE_KEY, token);
    else localStorage.removeItem(TOKEN_STORAGE_KEY);
  } catch {
    // ignore storage errors
  }
}

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.status = status;
    this.name = 'ApiError';
  }
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  const token = getStoredToken();
  if (token) {
    headers.set('Authorization', `Bearer ${token}`);
  }
  if (!(init.body instanceof FormData) && init.body && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json');
  }

  const res = await fetch(`${API_BASE}${path}`, { ...init, headers });
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const body = (await res.json()) as { detail?: string };
      if (body?.detail) detail = body.detail;
    } catch {
      const txt = await res.text().catch(() => '');
      if (txt) detail = txt.slice(0, 240);
    }
    throw new ApiError(detail, res.status);
  }
  return (await res.json()) as T;
}

export const api = {
  // Public / system
  health: () => request<HealthResponse>('/health'),
  systemConfig: () => request<PublicSystemConfig>('/v1/system/config'),

  // Auth
  register: (payload: { email: string; full_name: string; password: string }) =>
    request<AuthTokenResponse>('/v1/auth/register', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  login: (payload: { email: string; password: string }) =>
    request<AuthTokenResponse>('/v1/auth/login', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  me: () => request<UserProfile>('/v1/auth/me'),
  logout: () => request<{ logged_out: boolean }>('/v1/auth/logout', { method: 'POST' }),

  // Collections
  listCollections: () => request<CollectionItem[]>('/v1/collections'),
  createCollection: (payload: { name: string; description?: string }) =>
    request<CollectionItem>('/v1/collections', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  deleteCollection: (id: string) =>
    request<{ id: string; deleted: boolean }>(`/v1/collections/${id}`, { method: 'DELETE' }),

  // Documents
  listDocuments: (collectionId?: string) =>
    request<{ total_documents: number; documents: DocumentSummary[] }>(
      collectionId ? `/v1/documents?collection_id=${encodeURIComponent(collectionId)}` : '/v1/documents'
    ),
  ingestDocument: (formData: FormData) =>
    request<IngestResponse>('/v1/documents/ingest', {
      method: 'POST',
      body: formData,
    }),
  getDocumentChunks: (docId: string) =>
    request<{ doc_id: string; total_chunks: number; chunks: DocumentChunkItem[] }>(
      `/v1/documents/${encodeURIComponent(docId)}/chunks`
    ),
  reprocessDocument: (docId: string, chunkSize?: number, chunkOverlap?: number) => {
    const fd = new FormData();
    if (chunkSize) fd.append('chunk_size_tokens', String(chunkSize));
    if (chunkOverlap !== undefined) fd.append('chunk_overlap_tokens', String(chunkOverlap));
    return request<IngestResponse>(`/v1/documents/${encodeURIComponent(docId)}/reprocess`, {
      method: 'POST',
      body: fd,
    });
  },
  deleteDocument: (docId: string) =>
    request<{ doc_id: string; deleted: boolean }>(`/v1/documents/${encodeURIComponent(docId)}`, {
      method: 'DELETE',
    }),

  // Conversations & Queries
  listConversations: () => request<ConversationSummary[]>('/v1/conversations'),
  createConversation: (payload: { title?: string; collection_id?: string | null }) =>
    request<ConversationSummary>('/v1/conversations', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  getConversation: (id: string) => request<ConversationDetail>(`/v1/conversations/${id}`),
  deleteConversation: (id: string) =>
    request<{ id: string; deleted: boolean }>(`/v1/conversations/${id}`, { method: 'DELETE' }),

  listQueries: (limit = 50) => request<QueryHistoryItem[]>(`/v1/queries?limit=${limit}`),
  getQuery: (id: string) => request<QueryHistoryItem>(`/v1/queries/${id}`),
  submitFeedback: (
    queryId: string,
    payload: {
      human_rating?: number | null;
      human_faithfulness?: number | null;
      human_answer_relevance?: number | null;
      human_notes?: string | null;
    }
  ) =>
    request<QueryHistoryItem>(`/v1/queries/${queryId}/feedback`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  query: (payload: {
    query: string;
    conversation_id?: string | null;
    collection_id?: string | null;
    mode?: RetrievalMode;
    top_k?: number;
    use_reranker?: boolean | null;
    max_retries?: number | null;
    include_chunks?: boolean;
    include_trace?: boolean;
  }) =>
    request<QueryResponse>('/v1/query', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  // Real-time SSE streaming of LangGraph node executions
  async streamQuery(
    payload: {
      query: string;
      conversation_id?: string | null;
      collection_id?: string | null;
      mode?: RetrievalMode;
      top_k?: number;
      use_reranker?: boolean | null;
      max_retries?: number | null;
      include_chunks?: boolean;
      include_trace?: boolean;
    },
    handlers: {
      onMeta?: (conversationId: string) => void;
      onNode?: (node: string, step: TraceStep | null) => void;
      onFinal?: (response: QueryResponse) => void;
      onError?: (message: string, status?: number) => void;
    },
    signal?: AbortSignal
  ): Promise<void> {
    const token = getStoredToken();
    const res = await fetch(`${API_BASE}/v1/query/stream`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...(token ? { Authorization: `Bearer ${token}` } : {}),
      },
      body: JSON.stringify(payload),
      signal,
    });

    if (!res.ok) {
      let detail = `Streaming failed (${res.status})`;
      try {
        const err = (await res.json()) as { detail?: string };
        if (err?.detail) detail = err.detail;
      } catch {
        // ignore
      }
      throw new ApiError(detail, res.status);
    }

    const reader = res.body?.getReader();
    if (!reader) {
      throw new ApiError('Browser did not return a readable response stream.', 500);
    }

    const decoder = new TextDecoder();
    let buffer = '';
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split('\n\n');
      buffer = parts.pop() ?? '';
      for (const block of parts) {
        const dataLine = block
          .split('\n')
          .find((ln) => ln.startsWith('data: '));
        if (!dataLine) continue;
        try {
          const event = JSON.parse(dataLine.slice(6)) as {
            type: string;
            conversation_id?: string;
            node?: string;
            step?: TraceStep | null;
            response?: QueryResponse;
            detail?: string;
            status?: number;
          };
          if (event.type === 'meta' && event.conversation_id) {
            handlers.onMeta?.(event.conversation_id);
          } else if (event.type === 'node' && event.node) {
            handlers.onNode?.(event.node, event.step ?? null);
          } else if (event.type === 'final' && event.response) {
            handlers.onFinal?.(event.response);
          } else if (event.type === 'error') {
            handlers.onError?.(event.detail || 'Agent execution error', event.status);
          }
        } catch {
          // skip malformed SSE frame
        }
      }
    }
  },

  // Analytics
  analyticsOverview: () => request<AnalyticsOverview>('/v1/analytics/overview'),

  // Experiments
  listDatasets: () => request<ExperimentDataset[]>('/v1/experiments/datasets'),
  listExperiments: () => request<EvaluationExperiment[]>('/v1/experiments'),
  getExperiment: (id: string) => request<EvaluationExperiment>(`/v1/experiments/${id}`),
  runExperiment: (payload: {
    name: string;
    dataset_name: string;
    top_k: number;
    include_reranker: boolean;
    max_queries?: number | null;
  }) =>
    request<EvaluationExperiment>('/v1/experiments/run', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  deleteExperiment: (id: string) =>
    request<{ id: string; deleted: boolean }>(`/v1/experiments/${id}`, { method: 'DELETE' }),
};
