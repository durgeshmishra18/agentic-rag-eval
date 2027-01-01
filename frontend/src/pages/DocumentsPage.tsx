import { useCallback, useEffect, useState, type FormEvent } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  Eye,
  FileText,
  FolderPlus,
  Loader2,
  RefreshCw,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import { api, ApiError } from '../lib/api';
import type { CollectionItem, DocumentChunkItem, DocumentSummary } from '../lib/types';
import { formatBytes, formatDateTime } from '../lib/utils';
import { StatusBadge } from '../components/StatusBadge';

export function DocumentsPage() {
  const [documents, setDocuments] = useState<DocumentSummary[]>([]);
  const [collections, setCollections] = useState<CollectionItem[]>([]);
  const [selectedCollection, setSelectedCollection] = useState<string>('');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  // Upload form state
  const [file, setFile] = useState<File | null>(null);
  const [uploadCollectionId, setUploadCollectionId] = useState('');
  const [tags, setTags] = useState('');
  const [chunkSize, setChunkSize] = useState(450);
  const [chunkOverlap, setChunkOverlap] = useState(80);
  const [uploading, setUploading] = useState(false);

  // Collection form
  const [newColName, setNewColName] = useState('');
  const [newColDesc, setNewColDesc] = useState('');
  const [creatingCol, setCreatingCol] = useState(false);

  // Chunk preview modal
  const [inspectDoc, setInspectDoc] = useState<DocumentSummary | null>(null);
  const [chunks, setChunks] = useState<DocumentChunkItem[]>([]);
  const [loadingChunks, setLoadingChunks] = useState(false);

  const loadData = useCallback(async (colFilter = selectedCollection) => {
    try {
      const [docsRes, colsRes] = await Promise.all([
        api.listDocuments(colFilter || undefined),
        api.listCollections(),
      ]);
      setDocuments(docsRes.documents);
      setCollections(colsRes);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load documents.');
    } finally {
      setLoading(false);
    }
  }, [selectedCollection]);

  useEffect(() => {
    loadData(selectedCollection);
  }, [loadData, selectedCollection]);

  const handleUpload = async (e: FormEvent) => {
    e.preventDefault();
    if (!file) {
      setError('Select a PDF, Markdown, TXT, or DOCX file to upload.');
      return;
    }
    if (chunkOverlap >= chunkSize) {
      setError('Chunk overlap must be strictly less than chunk size.');
      return;
    }
    setError(null);
    setNotice(null);
    setUploading(true);
    try {
      const fd = new FormData();
      fd.append('file', file);
      if (uploadCollectionId) fd.append('collection_id', uploadCollectionId);
      if (tags.trim()) fd.append('tags', tags.trim());
      fd.append('chunk_size_tokens', String(chunkSize));
      fd.append('chunk_overlap_tokens', String(chunkOverlap));

      const res = await api.ingestDocument(fd);
      setNotice(
        `Indexed "${res.source}" (${res.chunk_count} chunks in ${res.latency_ms.toFixed(0)} ms)` +
          (res.duplicate_content ? ' — note: identical file content already exists under another name.' : '')
      );
      setFile(null);
      setTags('');
      const input = document.getElementById('doc-file-input') as HTMLInputElement | null;
      if (input) input.value = '';
      await loadData();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Document upload failed.');
      await loadData();
    } finally {
      setUploading(false);
    }
  };

  const handleCreateCollection = async (e: FormEvent) => {
    e.preventDefault();
    if (!newColName.trim()) return;
    setCreatingCol(true);
    setError(null);
    try {
      await api.createCollection({ name: newColName.trim(), description: newColDesc.trim() });
      setNewColName('');
      setNewColDesc('');
      await loadData();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Failed to create collection.');
    } finally {
      setCreatingCol(false);
    }
  };

  const handleDeleteCollection = async (id: string) => {
    setError(null);
    try {
      await api.deleteCollection(id);
      if (selectedCollection === id) setSelectedCollection('');
      if (uploadCollectionId === id) setUploadCollectionId('');
      await loadData('');
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Failed to delete collection.');
    }
  };

  const handleDeleteDoc = async (docId: string, name: string) => {
    setError(null);
    setNotice(null);
    try {
      await api.deleteDocument(docId);
      setNotice(`Deleted "${name}" and removed its vectors from Qdrant.`);
      await loadData();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Failed to delete document.');
    }
  };

  const handleReprocess = async (doc: DocumentSummary) => {
    setError(null);
    setNotice(null);
    try {
      const res = await api.reprocessDocument(doc.doc_id, doc.chunk_size_tokens, doc.chunk_overlap_tokens);
      setNotice(`Reprocessed "${doc.filename || doc.source}" (${res.chunk_count} chunks).`);
      await loadData();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Failed to reprocess document.');
      await loadData();
    }
  };

  const handleInspectChunks = async (doc: DocumentSummary) => {
    setInspectDoc(doc);
    setLoadingChunks(true);
    setChunks([]);
    try {
      const res = await api.getDocumentChunks(doc.doc_id);
      setChunks(res.chunks);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Failed to load indexed chunks.');
    } finally {
      setLoadingChunks(false);
    }
  };

  return (
    <div className="space-y-6 animate-fade-up">
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-slate-900">Document Management</h1>
        <p className="text-sm text-slate-600">
          Upload PDF, Markdown, TXT, and DOCX files into user-isolated collections with configurable
          chunking.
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

      {/* Upload + Collections Grid */}
      <div className="grid gap-6 lg:grid-cols-3">
        {/* Upload panel */}
        <form
          onSubmit={handleUpload}
          className="lg:col-span-2 rounded-xl border border-slate-200 bg-white p-5 shadow-xs space-y-4"
        >
          <div className="flex items-center gap-2 text-sm font-bold text-slate-900">
            <Upload className="h-4 w-4 text-teal-700" /> Upload &amp; Index Document
          </div>

          <div className="grid gap-4 sm:grid-cols-2">
            <div className="sm:col-span-2">
              <label htmlFor="doc-file-input" className="block text-xs font-semibold text-slate-700 mb-1">
                File (.pdf, .md, .markdown, .txt, .docx)
              </label>
              <input
                id="doc-file-input"
                type="file"
                accept=".pdf,.md,.markdown,.txt,.docx"
                onChange={(e) => setFile(e.target.files?.[0] || null)}
                className="block w-full rounded-lg border border-slate-300 text-sm file:mr-4 file:border-0 file:bg-teal-50 file:px-4 file:py-2 file:text-xs file:font-semibold file:text-teal-800 hover:file:bg-teal-100"
              />
            </div>

            <div>
              <label htmlFor="doc-collection" className="block text-xs font-semibold text-slate-700 mb-1">
                Collection
              </label>
              <select
                id="doc-collection"
                value={uploadCollectionId}
                onChange={(e) => setUploadCollectionId(e.target.value)}
                className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm outline-none focus:border-teal-600"
              >
                <option value="">Unassigned</option>
                {collections.map((c) => (
                  <option key={c.id} value={c.id}>
                    {c.name}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label htmlFor="doc-tags" className="block text-xs font-semibold text-slate-700 mb-1">
                Tags (comma-separated)
              </label>
              <input
                id="doc-tags"
                type="text"
                value={tags}
                onChange={(e) => setTags(e.target.value)}
                placeholder="architecture, retrieval"
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm outline-none focus:border-teal-600"
              />
            </div>

            <div>
              <label htmlFor="doc-chunk-size" className="block text-xs font-semibold text-slate-700 mb-1">
                Chunk size (tokens)
              </label>
              <input
                id="doc-chunk-size"
                type="number"
                min={50}
                max={2000}
                value={chunkSize}
                onChange={(e) => setChunkSize(Number(e.target.value))}
                className="w-full rounded-lg border border-slate-300 px-3 py-2 font-mono text-sm outline-none focus:border-teal-600"
              />
            </div>

            <div>
              <label htmlFor="doc-chunk-overlap" className="block text-xs font-semibold text-slate-700 mb-1">
                Chunk overlap (tokens)
              </label>
              <input
                id="doc-chunk-overlap"
                type="number"
                min={0}
                max={500}
                value={chunkOverlap}
                onChange={(e) => setChunkOverlap(Number(e.target.value))}
                className="w-full rounded-lg border border-slate-300 px-3 py-2 font-mono text-sm outline-none focus:border-teal-600"
              />
            </div>
          </div>

          <button
            type="submit"
            disabled={uploading || !file}
            className="inline-flex items-center gap-2 rounded-lg bg-teal-700 px-4 py-2 text-sm font-semibold text-white hover:bg-teal-800 disabled:opacity-60 transition-colors"
          >
            {uploading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Upload className="h-4 w-4" />}
            {uploading ? 'Parsing & Indexing...' : 'Upload & Index'}
          </button>
        </form>

        {/* Collections panel */}
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs flex flex-col gap-4">
          <div className="flex items-center gap-2 text-sm font-bold text-slate-900">
            <FolderPlus className="h-4 w-4 text-teal-700" /> Collections
          </div>

          <form onSubmit={handleCreateCollection} className="space-y-2">
            <input
              type="text"
              value={newColName}
              onChange={(e) => setNewColName(e.target.value)}
              placeholder="New collection name"
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm outline-none focus:border-teal-600"
            />
            <input
              type="text"
              value={newColDesc}
              onChange={(e) => setNewColDesc(e.target.value)}
              placeholder="Short description (optional)"
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs outline-none focus:border-teal-600"
            />
            <button
              type="submit"
              disabled={creatingCol || !newColName.trim()}
              className="w-full rounded-lg border border-teal-200 bg-teal-50 px-3 py-2 text-xs font-semibold text-teal-800 hover:bg-teal-100 disabled:opacity-60"
            >
              {creatingCol ? 'Creating...' : 'Create Collection'}
            </button>
          </form>

          <div className="space-y-1.5 max-h-48 overflow-y-auto">
            <button
              type="button"
              onClick={() => setSelectedCollection('')}
              className={`w-full flex items-center justify-between rounded-lg px-3 py-2 text-xs font-medium ${
                selectedCollection === '' ? 'bg-slate-900 text-white' : 'bg-slate-50 text-slate-700 hover:bg-slate-100'
              }`}
            >
              <span>All documents</span>
            </button>
            {collections.map((c) => (
              <div
                key={c.id}
                className={`flex items-center justify-between rounded-lg px-3 py-2 text-xs ${
                  selectedCollection === c.id ? 'bg-teal-700 text-white' : 'bg-slate-50 text-slate-700'
                }`}
              >
                <button
                  type="button"
                  onClick={() => setSelectedCollection(c.id)}
                  className="text-left min-w-0 flex-1 truncate font-medium"
                >
                  {c.name}{' '}
                  <span className="opacity-70">
                    ({c.document_count} docs · {c.chunk_count} ch)
                  </span>
                </button>
                <button
                  type="button"
                  title="Delete collection"
                  onClick={() => handleDeleteCollection(c.id)}
                  className="ml-2 opacity-70 hover:opacity-100"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Document table */}
      <div className="rounded-xl border border-slate-200 bg-white shadow-xs overflow-hidden">
        <div className="flex items-center justify-between border-b border-slate-200 px-5 py-3.5">
          <h2 className="text-sm font-bold text-slate-900">
            Indexed Documents ({documents.length})
          </h2>
        </div>

        {loading ? (
          <div className="p-8 text-center text-sm text-slate-500">
            <Loader2 className="mx-auto mb-2 h-5 w-5 animate-spin text-teal-700" />
            Loading documents...
          </div>
        ) : documents.length === 0 ? (
          <div className="p-10 text-center">
            <FileText className="mx-auto h-8 w-8 text-slate-300" />
            <p className="mt-2 text-sm font-medium text-slate-700">No documents in this view</p>
            <p className="text-xs text-slate-500">Upload a document above to populate your vector index.</p>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-slate-200 bg-slate-50 text-xs text-slate-500">
                <tr>
                  <th className="px-5 py-3 font-medium">Document</th>
                  <th className="px-4 py-3 font-medium">Collection</th>
                  <th className="px-4 py-3 font-medium">Status</th>
                  <th className="px-4 py-3 font-medium text-right">Chunks</th>
                  <th className="px-4 py-3 font-medium">Chunk Config</th>
                  <th className="px-4 py-3 font-medium">Uploaded</th>
                  <th className="px-5 py-3 font-medium text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {documents.map((doc) => (
                  <tr key={doc.doc_id} className="hover:bg-slate-50/70">
                    <td className="px-5 py-3.5">
                      <p className="font-medium text-slate-900">{doc.filename || doc.source}</p>
                      <p className="text-xs text-slate-500">
                        {doc.file_type.toUpperCase()} · {formatBytes(doc.file_size_bytes)}
                        {doc.tags.length > 0 ? ` · ${doc.tags.join(', ')}` : ''}
                      </p>
                      {doc.error_message && (
                        <p className="mt-1 text-xs text-rose-700">{doc.error_message}</p>
                      )}
                    </td>
                    <td className="px-4 py-3.5 text-xs text-slate-600">
                      {doc.collection_name || 'Unassigned'}
                    </td>
                    <td className="px-4 py-3.5">
                      <StatusBadge
                        tone={
                          doc.status === 'indexed'
                            ? 'emerald'
                            : doc.status === 'failed'
                            ? 'rose'
                            : 'sky'
                        }
                      >
                        {doc.status}
                      </StatusBadge>
                    </td>
                    <td className="px-4 py-3.5 text-right font-mono text-xs text-slate-800">
                      {doc.chunk_count}
                    </td>
                    <td className="px-4 py-3.5 font-mono text-xs text-slate-600">
                      {doc.chunk_size_tokens} / {doc.chunk_overlap_tokens}
                    </td>
                    <td className="px-4 py-3.5 text-xs text-slate-500 whitespace-nowrap">
                      {formatDateTime(doc.created_at)}
                    </td>
                    <td className="px-5 py-3.5">
                      <div className="flex items-center justify-end gap-1.5">
                        {doc.status === 'indexed' && (
                          <button
                            type="button"
                            onClick={() => handleInspectChunks(doc)}
                            title="Inspect indexed chunks"
                            className="rounded-md border border-slate-200 p-1.5 text-slate-600 hover:bg-slate-100"
                          >
                            <Eye className="h-3.5 w-3.5" />
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={() => handleReprocess(doc)}
                          title="Reprocess document"
                          className="rounded-md border border-slate-200 p-1.5 text-slate-600 hover:bg-teal-50 hover:text-teal-700"
                        >
                          <RefreshCw className="h-3.5 w-3.5" />
                        </button>
                        <button
                          type="button"
                          onClick={() => handleDeleteDoc(doc.doc_id, doc.filename || doc.source)}
                          title="Delete document"
                          className="rounded-md border border-slate-200 p-1.5 text-slate-600 hover:bg-rose-50 hover:text-rose-700"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Chunk inspector modal */}
      {inspectDoc && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/40 p-4 backdrop-blur-[1px]">
          <div className="flex max-h-[85vh] w-full max-w-3xl flex-col rounded-2xl border border-slate-200 bg-white shadow-xl">
            <div className="flex items-center justify-between border-b border-slate-200 px-5 py-4">
              <div>
                <h3 className="text-base font-bold text-slate-900">
                  Indexed Chunks — {inspectDoc.filename || inspectDoc.source}
                </h3>
                <p className="text-xs text-slate-500 font-mono">{inspectDoc.doc_id}</p>
              </div>
              <button
                type="button"
                aria-label="Close modal"
                onClick={() => setInspectDoc(null)}
                className="rounded-lg p-1.5 text-slate-500 hover:bg-slate-100"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="flex-1 overflow-y-auto p-5 space-y-3">
              {loadingChunks ? (
                <div className="flex items-center justify-center py-8 text-sm text-slate-500">
                  <Loader2 className="mr-2 h-4 w-4 animate-spin text-teal-700" />
                  Loading chunks from Qdrant...
                </div>
              ) : chunks.length === 0 ? (
                <p className="text-sm text-slate-500">No chunks found in Qdrant for this document.</p>
              ) : (
                chunks.map((c) => (
                  <div key={c.chunk_id} className="rounded-lg border border-slate-200 bg-slate-50 p-3.5">
                    <div className="flex flex-wrap items-center justify-between gap-2 text-xs mb-2">
                      <span className="font-mono font-semibold text-teal-800">
                        #{c.chunk_index + 1} · {c.chunk_id}
                      </span>
                      <span className="text-slate-500">
                        {c.section}
                        {c.page_number ? ` · p.${c.page_number}` : ''} · {c.token_count} tok
                      </span>
                    </div>
                    <pre className="whitespace-pre-wrap text-xs text-slate-700 leading-relaxed">
                      {c.text}
                    </pre>
                  </div>
                ))
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
