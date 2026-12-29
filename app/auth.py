"""Static-token authentication."""

from __future__ import annotations

import secrets
from typing import Annotated

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .errors import ApiError

bearer_scheme = HTTPBearer(
    auto_error=False,
    scheme_name="StaticToken",
    description=(
        "Static API token. Send `Authorization: Bearer <API_TOKEN>` or `X-API-Key: <API_TOKEN>`."
    ),
)


def _token_matches(candidate: str, expected: str) -> bool:
    if not candidate:
        return False
    return secrets.compare_digest(candidate.encode("utf-8"), expected.encode("utf-8"))


async def require_api_token(
    request: Request,
    bearer: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
) -> None:
    """Accept a valid Bearer token or X-API-Key header.

    Tokens in query strings are deliberately not accepted because URLs tend to
    end up in access logs and browser history.
    """

    expected: str = request.app.state.settings.api_token

    candidates: list[str] = []
    if bearer is not None and bearer.scheme.lower() == "bearer" and bearer.credentials:
        candidates.append(bearer.credentials)

    api_key = request.headers.get("x-api-key")
    if api_key:
        candidates.append(api_key)

    for candidate in candidates:
        if _token_matches(candidate, expected):
            return

    raise ApiError(
        401,
        "unauthorized",
        "Missing or invalid API token.",
        headers={"WWW-Authenticate": 'Bearer realm="nudity-check-api"'},
    )
