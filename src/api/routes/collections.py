"""Document collection management routes with strict user ownership isolation."""

from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from src.api.auth import CurrentUserDep, DbDep
from src.db.models import Collection, DocumentRecord

router = APIRouter(prefix="/v1/collections", tags=["collections"])


class CollectionCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    description: str = Field(default="", max_length=500)


class CollectionUpdateRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=500)


class CollectionResponse(BaseModel):
    id: str
    name: str
    description: str
    document_count: int = 0
    chunk_count: int = 0
    created_at: datetime


@router.get("", response_model=list[CollectionResponse])
async def list_collections(current_user: CurrentUserDep, db: DbDep) -> list[CollectionResponse]:
    """List all document collections owned by the authenticated user."""
    cols = db.scalars(
        select(Collection)
        .where(Collection.owner_id == current_user.id)
        .order_by(Collection.created_at.asc())
    ).all()

    counts = {
        row[0]: (int(row[1] or 0), int(row[2] or 0))
        for row in db.execute(
            select(
                DocumentRecord.collection_id,
                func.count(DocumentRecord.id),
                func.sum(DocumentRecord.chunk_count),
            )
            .where(DocumentRecord.owner_id == current_user.id)
            .group_by(DocumentRecord.collection_id)
        ).all()
    }

    return [
        CollectionResponse(
            id=c.id,
            name=c.name,
            description=c.description,
            document_count=counts.get(c.id, (0, 0))[0],
            chunk_count=counts.get(c.id, (0, 0))[1],
            created_at=c.created_at,
        )
        for c in cols
    ]


@router.post("", response_model=CollectionResponse, status_code=status.HTTP_201_CREATED)
async def create_collection(
    payload: CollectionCreateRequest,
    current_user: CurrentUserDep,
    db: DbDep,
) -> CollectionResponse:
    """Create a new document collection for the authenticated user."""
    name = payload.name.strip()
    dup = db.scalar(
        select(Collection).where(Collection.owner_id == current_user.id, Collection.name == name)
    )
    if dup is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Collection {name!r} already exists.",
        )
    col = Collection(
        owner_id=current_user.id,
        name=name,
        description=payload.description.strip(),
    )
    db.add(col)
    db.commit()
    db.refresh(col)
    return CollectionResponse(
        id=col.id,
        name=col.name,
        description=col.description,
        document_count=0,
        chunk_count=0,
        created_at=col.created_at,
    )


@router.patch("/{collection_id}", response_model=CollectionResponse)
async def update_collection(
    collection_id: str,
    payload: CollectionUpdateRequest,
    current_user: CurrentUserDep,
    db: DbDep,
) -> CollectionResponse:
    """Rename or update the description of a user-owned collection."""
    col = db.scalar(
        select(Collection).where(
            Collection.id == collection_id, Collection.owner_id == current_user.id
        )
    )
    if col is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Collection not found.")
    if payload.name is not None:
        new_name = payload.name.strip()
        dup = db.scalar(
            select(Collection).where(
                Collection.owner_id == current_user.id,
                Collection.name == new_name,
                Collection.id != col.id,
            )
        )
        if dup is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Collection {new_name!r} already exists.",
            )
        col.name = new_name
    if payload.description is not None:
        col.description = payload.description.strip()
    db.commit()
    db.refresh(col)
    doc_cnt, chunk_cnt = db.execute(
        select(func.count(DocumentRecord.id), func.sum(DocumentRecord.chunk_count)).where(
            DocumentRecord.owner_id == current_user.id,
            DocumentRecord.collection_id == col.id,
        )
    ).one()
    return CollectionResponse(
        id=col.id,
        name=col.name,
        description=col.description,
        document_count=int(doc_cnt or 0),
        chunk_count=int(chunk_cnt or 0),
        created_at=col.created_at,
    )


@router.delete("/{collection_id}")
async def delete_collection(
    collection_id: str,
    current_user: CurrentUserDep,
    db: DbDep,
) -> dict[str, object]:
    """Delete a collection; documents inside remain indexed but become unassigned."""
    col = db.scalar(
        select(Collection).where(
            Collection.id == collection_id, Collection.owner_id == current_user.id
        )
    )
    if col is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Collection not found.")
    db.delete(col)
    db.commit()
    return {"id": collection_id, "deleted": True}
