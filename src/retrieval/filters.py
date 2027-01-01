"""Translate RetrievalFilter models into native Qdrant Filter objects."""

from __future__ import annotations

from qdrant_client import models

from src.retrieval.models import RetrievalFilter


def _match_condition(key: str, values: list[str]) -> models.FieldCondition:
    if len(values) == 1:
        return models.FieldCondition(key=key, match=models.MatchValue(value=values[0]))
    return models.FieldCondition(key=key, match=models.MatchAny(any=values))


def build_qdrant_filter(retrieval_filter: RetrievalFilter | None) -> models.Filter | None:
    """Build a Qdrant Filter from optional structured metadata constraints."""
    if retrieval_filter is None or retrieval_filter.is_empty():
        return None

    must: list[models.Condition] = []
    if retrieval_filter.doc_ids:
        must.append(_match_condition("doc_id", retrieval_filter.doc_ids))
    if retrieval_filter.sources:
        must.append(_match_condition("source", retrieval_filter.sources))
    if retrieval_filter.file_types:
        must.append(_match_condition("file_type", retrieval_filter.file_types))
    if retrieval_filter.sections:
        must.append(_match_condition("section", retrieval_filter.sections))
    if retrieval_filter.tags:
        must.append(_match_condition("tags", retrieval_filter.tags))
    if retrieval_filter.owner_id:
        must.append(
            models.FieldCondition(
                key="owner_id",
                match=models.MatchValue(value=retrieval_filter.owner_id),
            )
        )
    if retrieval_filter.collection_id:
        must.append(
            models.FieldCondition(
                key="collection_id",
                match=models.MatchValue(value=retrieval_filter.collection_id),
            )
        )

    return models.Filter(must=must)
