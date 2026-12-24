import hmac
from typing import Annotated, Any

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.core.config import _ProjectConfig
from app.core.dependencies import get_project_config
from app.core.schemas import DetailResponse

_bearer = HTTPBearer(auto_error=False, scheme_name="operatorKey")

OPERATOR_RESPONSES: dict[int | str, dict[str, Any]] = {
    401: {"model": DetailResponse, "description": "Missing or wrong operator key."},
    503: {"model": DetailResponse, "description": "The server has no operator key."},
}


def require_operator(
    config: Annotated[_ProjectConfig, Depends(get_project_config)],
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> None:
    """Lets the request through only with the shared operator key.

    Raises:
        HTTPException: 503 if the server has no key configured, so the routes are
            closed by default, and 401 if the key is missing or wrong.
    """
    if not config.OPS_API_KEY:
        raise HTTPException(503, "OPS_API_KEY is not configured on the server")
    received = credentials.credentials if credentials else ""
    if not hmac.compare_digest(received.encode(), config.OPS_API_KEY.encode()):
        raise HTTPException(
            401, "Invalid operator key", headers={"WWW-Authenticate": "Bearer"}
        )
