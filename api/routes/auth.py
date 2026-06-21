"""
Authentication endpoints. NOTE: this scaffold uses a hardcoded demo user
table for local development — replace `_DEMO_USERS` with a real user
store (DB table, LDAP/AD bind, or SSO integration) before any real
deployment.
"""
from __future__ import annotations

# ============================================================================
# 🎓 BEGINNER GUIDE
# ============================================================================
# `passlib`'s `CryptContext` handles PASSWORD HASHING. A critical security
# rule: NEVER store a user's actual password anywhere, not even encrypted
# in a way that could be reversed. Instead, store a one-way HASH of it
# (`pwd_context.hash(password)`) — you can check a login attempt by
# hashing the SUBMITTED password and comparing hashes (`pwd_context.verify`),
# but you can never recover the original password from the stored hash.
# "bcrypt" is the specific hashing algorithm used here — it's deliberately
# slow (by design) to make brute-force password guessing impractical.
#
# 🚀 PRODUCTION UPGRADE PATH — replacing the demo user table (flagged,
#    not papered over — `_DEMO_USERS` below is NOT safe to ship as-is)
#   This file hardcodes 3 demo users with hardcoded passwords. That's only
#   OK for local development. Before any real deployment:
#     1. Replace `_DEMO_USERS` with a real lookup — either:
#        (a) a database table (e.g. a `users` table in Postgres, queried
#            via SQLAlchemy or similar) storing username + password_hash + role, or
#        (b) an LDAP/Active Directory bind if your company already has a
#            corporate directory (Genpact's OMT almost certainly does) —
#            you'd authenticate by attempting an LDAP bind with the
#            submitted credentials instead of comparing local hashes, or
#        (c) SSO/OIDC (e.g. Okta, Azure AD / Entra ID) — in this model you
#            DON'T implement login here at all; you redirect the user to
#            the SSO provider, and this endpoint instead validates an
#            OIDC token the provider gives back. `fastapi`'s
#            `OAuth2AuthorizationCodeBearer` or a library like `Authlib`
#            handles this flow.
#     2. Whichever you choose, the REST of the codebase doesn't need to
#        change — `create_access_token(user_id, role)` in
#        api/dependencies.py is called the same way regardless of how you
#        determined the user_id/role were valid. That's the benefit of
#        keeping "how do we verify who this is" (this file) separate from
#        "how do we use that identity afterward" (JWT + RBAC in
#        dependencies.py).
#     3. Remove the hardcoded demo passwords from source control entirely
#        once a real identity store is wired in — don't even leave them
#        as a commented-out fallback.
# ============================================================================


from fastapi import APIRouter, HTTPException, status
from passlib.context import CryptContext

from api.dependencies import create_access_token, create_refresh_token, decode_token
from api.schemas import LoginRequest, TokenResponse
from models.data_models import UserRole
from logger.audit_logger import record_security_event

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

# username -> (hashed_password, role). Replace with a real identity store.
_DEMO_USERS = {
    "omt_user": (pwd_context.hash("change-me-omt"), UserRole.OMT),
    "stakeholder_user": (pwd_context.hash("change-me-stakeholder"), UserRole.STAKEHOLDER),
    "admin": (pwd_context.hash("change-me-admin"), UserRole.ADMIN),
}


@router.post("/login", response_model=TokenResponse)
async def login(payload: LoginRequest) -> TokenResponse:
    record = _DEMO_USERS.get(payload.username)
    if not record or not pwd_context.verify(payload.password, record[0]):
        record_security_event(payload.username, "failed_login", "invalid credentials")
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid username or password")

    _, role = record
    return TokenResponse(
        access_token=create_access_token(payload.username, role),
        refresh_token=create_refresh_token(payload.username),
        role=role.value,
    )


@router.post("/refresh", response_model=TokenResponse)
async def refresh(refresh_token: str) -> TokenResponse:
    payload = decode_token(refresh_token)
    if payload.get("type") != "refresh":
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Not a refresh token")

    user_id = payload["sub"]
    record = _DEMO_USERS.get(user_id)
    role = record[1] if record else UserRole.OMT
    return TokenResponse(
        access_token=create_access_token(user_id, role),
        refresh_token=create_refresh_token(user_id),
        role=role.value,
    )
