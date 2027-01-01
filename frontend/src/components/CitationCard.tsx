import { useState } from 'react';
import { CheckCircle2, ChevronDown, ChevronUp, FileText, ShieldAlert, ShieldCheck } from 'lucide-react';
import type { CitationClaim, RetrievedChunk } from '../lib/types';
import { StatusBadge } from './StatusBadge';

function methodLabel(method: CitationClaim['verification_method']): string {
  switch (method) {
    case 'exact_substring':
      return 'Exact substring';
    case 'normalized_substring':
      return 'Normalized match';
    case 'fuzzy_match':
      return 'Fuzzy match';
    default:
      return 'Rejected';
  }
}

export function CitationCard({
  claim,
  chunk,
  index,
}: {
  claim: CitationClaim;
  chunk?: RetrievedChunk;
  index: number;
}) {
  const [expanded, setExpanded] = useState(false);

  return (
    <div
      className={`rounded-lg border p-3.5 transition-colors ${
        claim.verified
          ? 'border-emerald-200 bg-emerald-50/40'
          : 'border-rose-200 bg-rose-50/40'
      }`}
    >
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="flex items-start gap-2.5 min-w-0 flex-1">
          {claim.verified ? (
            <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-emerald-700" />
          ) : (
            <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-rose-700" />
          )}
          <div className="min-w-0 flex-1">
            <p className="text-sm font-medium text-slate-900">
              <span className="font-mono text-xs text-slate-500 mr-1.5">[{index + 1}]</span>
              {claim.claim_text}
            </p>
            <div className="mt-1.5 flex flex-wrap items-center gap-2 text-xs text-slate-600">
              {claim.source && (
                <span className="inline-flex items-center gap-1 font-medium text-slate-700">
                  <FileText className="h-3.5 w-3.5" />
                  {claim.source}
                  {claim.page_number ? ` · p.${claim.page_number}` : ''}
                </span>
              )}
              {claim.section && (
                <span className="text-slate-500 truncate max-w-[260px]">{claim.section}</span>
              )}
              <span className="font-mono text-[11px] text-slate-500">{claim.chunk_id}</span>
            </div>
          </div>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <StatusBadge tone={claim.verified ? 'emerald' : 'rose'}>
            {methodLabel(claim.verification_method)} · {(claim.match_score * 100).toFixed(0)}%
          </StatusBadge>
          <button
            type="button"
            onClick={() => setExpanded((v) => !v)}
            className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-white px-2 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
          >
            {expanded ? (
              <>
                Hide <ChevronUp className="h-3.5 w-3.5" />
              </>
            ) : (
              <>
                Source <ChevronDown className="h-3.5 w-3.5" />
              </>
            )}
          </button>
        </div>
      </div>

      {expanded && (
        <div className="mt-3 space-y-2.5 border-t border-slate-200/80 pt-3">
          <div>
            <p className="text-[11px] font-semibold uppercase tracking-wide text-slate-500 mb-1">
              Cited verbatim quote
            </p>
            <blockquote className="rounded-md border-l-2 border-slate-400 bg-white px-3 py-2 text-xs text-slate-800 font-mono leading-relaxed">
              &ldquo;{claim.exact_quote}&rdquo;
            </blockquote>
          </div>

          <p className="text-xs text-slate-600 flex items-center gap-1.5">
            <CheckCircle2 className="h-3.5 w-3.5 text-slate-400 shrink-0" />
            {claim.reason}
          </p>

          {chunk && (
            <div>
              <div className="flex items-center justify-between mb-1">
                <p className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                  Full retrieved passage (rank #{chunk.rank})
                </p>
                <span className="font-mono text-[11px] text-slate-500">
                  retrieval={chunk.retrieval_score.toFixed(4)}
                  {chunk.rerank_score !== null ? ` · rerank=${chunk.rerank_score.toFixed(4)}` : ''}
                </span>
              </div>
              <pre className="max-h-56 overflow-y-auto whitespace-pre-wrap rounded-md border border-slate-200 bg-white p-3 text-xs text-slate-700 leading-relaxed">
                {chunk.text}
              </pre>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
