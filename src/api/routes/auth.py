"""User registration, login, session introspection, and logout routes."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field
from sqlalchemy import select

from src.api.auth import (
    CurrentUserDep,
    DbDep,
    create_access_token,
    hash_password,
    verify_password,
)
from src.api.dependencies import AppContainer, get_container
from src.api.rate_limit import client_rate_key, rate_limiter
from src.db.models import Collection, User

router = APIRouter(prefix="/v1/auth", tags=["auth"])
ContainerDep = Annotated[AppContainer, Depends(get_container)]


class RegisterRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=255)
    full_name: str = Field(..., min_length=2, max_length=120)
    password: str = Field(..., min_length=8, max_length=128)


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=255)
    password: str = Field(..., min_length=1, max_length=128)


class UserProfile(BaseModel):
    id: str
    email: str
    full_name: str
    role: str
    created_at: datetime


class AuthTokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    user: UserProfile


def _normalize_email(email: str) -> str:
    cleaned = email.strip().lower()
    if "@" not in cleaned or "." not in cleaned.split("@", 1)[-1]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Please provide a valid email address.",
        )
    return cleaned


@router.post("/register", response_model=AuthTokenResponse, status_code=status.HTTP_201_CREATED)
async def register_user(
    payload: RegisterRequest,
    request: Request,
    container: ContainerDep,
    db: DbDep,
) -> AuthTokenResponse:
    """Register a new user account, create a default collection, and return a JWT token."""
    if container.settings.rate_limit_enabled:
        rate_limiter.check(
            client_rate_key(request, "auth"),
            limit=container.settings.rate_limit_auth_per_minute,
        )
    email = _normalize_email(payload.email)
    existing = db.scalar(select(User).where(User.email == email))
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )

    user = User(
        email=email,
        full_name=payload.full_name.strip(),
        password_hash=hash_password(payload.password),
        role="user",
    )
    db.add(user)
    db.flush()

    default_col = Collection(
        owner_id=user.id,
        name="General",
        description="Default document collection",
    )
    db.add(default_col)
    db.commit()
    db.refresh(user)

    token, expires_in = create_access_token(user, container.settings)
    return AuthTokenResponse(
        access_token=token,
        expires_in=expires_in,
        user=UserProfile(
            id=user.id,
            email=user.email,
            full_name=user.full_name,
            role=user.role,
            created_at=user.created_at,
        ),
    )


@router.post("/login", response_model=AuthTokenResponse)
async def login_user(
    payload: LoginRequest,
    request: Request,
    container: ContainerDep,
    db: DbDep,
) -> AuthTokenResponse:
    """Authenticate an existing user and issue a signed JWT access token."""
    if container.settings.rate_limit_enabled:
        rate_limiter.check(
            client_rate_key(request, "auth"),
            limit=container.settings.rate_limit_auth_per_minute,
        )
    email = payload.email.strip().lower()
    user = db.scalar(select(User).where(User.email == email))
    if user is None or not user.is_active or not verify_password(payload.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token, expires_in = create_access_token(user, container.settings)
    return AuthTokenResponse(
        access_token=token,
        expires_in=expires_in,
        user=UserProfile(
            id=user.id,
            email=user.email,
            full_name=user.full_name,
            role=user.role,
            created_at=user.created_at,
        ),
    )


@router.get("/me", response_model=UserProfile)
async def get_me(current_user: CurrentUserDep) -> UserProfile:
    """Return the authenticated user's profile."""
    return UserProfile(
        id=current_user.id,
        email=current_user.email,
        full_name=current_user.full_name,
        role=current_user.role,
        created_at=current_user.created_at,
    )


@router.post("/logout")
async def logout_user(current_user: CurrentUserDep) -> dict[str, bool]:
    """Stateless JWT logout endpoint; clients discard their stored token."""
    return {"logged_out": True}
