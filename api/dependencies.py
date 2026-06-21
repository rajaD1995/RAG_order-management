"""
Dependency-injection wiring for the FastAPI app: JWT auth/RBAC, rate
limiting, and singleton instances of the heavy components (vector store,
retriever, cache manager, etc.) built once at startup and reused per
request via app.state.
"""
from __future__ import annotations

# ============================================================================
# 🎓 BEGINNER GUIDE — FastAPI's "Dependency Injection" pattern
# ============================================================================
# `Depends(...)` is FastAPI's core pattern: instead of writing auth-check
# code inside every single route function, you write it ONCE as a
# function (e.g. `get_current_user`), and any route that needs it just
# declares `user: Dict = Depends(get_current_user)` as a parameter.
# FastAPI automatically calls `get_current_user` before running your route,
# and passes its return value in as `user`. If `get_current_user` raises
# an HTTPException (e.g. bad token), the route function never even runs —
# the error response goes straight back to the caller. This is how
# `require_role(...)` and `enforce_rate_limit` below get reused across
# every protected endpoint in api/routes/*.py without copy-pasting checks.
#
# JWT (JSON Web Token) refresher: `create_access_token` packs the user_id
# + role + an expiry time into a signed token string. The signature (made
# with JWT_SECRET) means the server can later verify the token wasn't
# tampered with, WITHOUT needing a database lookup on every request — the
# token carries its own proof of validity. That's why JWTs are popular for
# APIs: stateless auth, no server-side session storage needed.
#
# 💼 INTERVIEW ANGLE — "How does authentication/authorization work here?"
#   - AUTHENTICATION (who are you?) = JWT validation in `get_current_user`.
#   - AUTHORIZATION (what are you allowed to do?) = `require_role(...)`,
#     i.e. Role-Based Access Control (RBAC) — comparing the role embedded
#     in the token against the roles a given endpoint allows (see
#     api/routes/admin.py using `require_role(UserRole.ADMIN)`).
#   - Access tokens are short-lived (60 min) on purpose — if one leaks,
#     the damage window is small. Refresh tokens are longer-lived (7 days)
#     and ONLY used to get a new access token, never sent with normal API
#     calls — this two-token pattern limits how long a stolen token stays
#     useful.
#
# 🚀 PRODUCTION UPGRADE PATH #1 — rate limiting (explicitly flagged, not hidden)
#   `_rate_limit_store` is a plain Python dict living in this process's
#   memory. That breaks the moment you run more than one instance of this
#   API (e.g. behind a load balancer, or multiple Docker/ECS replicas) —
#   each instance would track rate limits SEPARATELY, so a user could
#   actually make `limit x number_of_instances` requests per hour instead
#   of `limit`. To fix this for a multi-instance deployment:
#     1. Move the counter into Redis (already a dependency in this
#        project via cache/) instead of a Python dict.
#     2. Use a Redis sorted set per user: `ZADD ratelimit:{user_id} {now} {now}`
#        then `ZREMRANGEBYSCORE` to drop entries older than the 1-hour
#        window, then `ZCARD` to count what's left — this is the standard
#        "sliding window" rate-limit pattern and works correctly no matter
#        how many API instances are running, because they all share the
#        same Redis.
#     3. Libraries like `slowapi` or `fastapi-limiter` implement this
#        pattern for you if you'd rather not hand-roll the Redis commands.
#
# 🚀 PRODUCTION UPGRADE PATH #2 — JWT secret
#   `JWT_SECRET` falls back to a hardcoded dev string if `JWT_SECRET_KEY`
#   isn't set in your environment. That fallback must NEVER be reachable
#   in a real deployment — set `JWT_SECRET_KEY` to a long random value
#   (e.g. `openssl rand -hex 32`) in your real `.env`/secrets manager, and
#   consider making the app refuse to start at all if it detects the
#   fallback value is still in use outside `APP_ENVIRONMENT=development`.
# ============================================================================


import time
from datetime import datetime, timedelta
from typing import Dict

import jwt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordBearer

from models.data_models import UserRole
from utils.config_loader import get
from utils.exception_handler import RateLimitExceededError

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/auth/login")

JWT_SECRET = get("security.jwt.secret_key") or "dev-only-change-me"  # override via JWT_SECRET_KEY env var
JWT_ALGORITHM = "HS256"

# In-memory rate limit store for the scaffold: {user_id: [(timestamp), ...]}
# Swap for a Redis-backed sliding window in production for multi-instance
# deployments.
_rate_limit_store: Dict[str, list] = {}


def create_access_token(user_id: str, role: UserRole) -> str:
    expire_minutes = get("security.jwt.access_token_expire_minutes", 60)
    payload = {
        "sub": user_id,
        "role": role.value,
        "exp": datetime.utcnow() + timedelta(minutes=expire_minutes),
        "iat": datetime.utcnow(),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def create_refresh_token(user_id: str) -> str:
    expire_days = get("security.jwt.refresh_token_expire_days", 7)
    payload = {"sub": user_id, "exp": datetime.utcnow() + timedelta(days=expire_days), "type": "refresh"}
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def decode_token(token: str) -> Dict:
    try:
        return jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
    except jwt.PyJWTError as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=f"Invalid token: {exc}")


async def get_current_user(token: str = Depends(oauth2_scheme)) -> Dict:
    payload = decode_token(token)
    return {"user_id": payload["sub"], "role": payload.get("role", UserRole.OMT.value)}


def require_role(*allowed_roles: UserRole):
    """Usage: Depends(require_role(UserRole.ADMIN))"""

    async def _checker(user: Dict = Depends(get_current_user)) -> Dict:
        if user["role"] not in [r.value for r in allowed_roles]:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Insufficient permissions")
        return user

    return _checker


async def enforce_rate_limit(user: Dict = Depends(get_current_user)) -> Dict:
    limit = get("security.rate_limit.queries_per_hour", 100)
    user_id = user["user_id"]
    now = time.time()
    window_start = now - 3600

    timestamps = [t for t in _rate_limit_store.get(user_id, []) if t > window_start]
    if len(timestamps) >= limit:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Try again later.",
        )
    timestamps.append(now)
    _rate_limit_store[user_id] = timestamps
    return user


def get_app_state(request: Request):
    """Access singletons (retriever, cache_manager, etc.) wired up in
    api/main.py's lifespan handler."""
    return request.app.state
