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
}


def require_operator(
    config: Annotated[_ProjectConfig, Depends(get_project_config)],
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> None:
    """Lets the request through only with the shared operator key.

    Raises:
        HTTPException: 401 if the key is missing or wrong. A server without a key
            rejects every request in the same way, to not reveal its configuration.
    """
    expected = config.OPS_API_KEY or ""
    received = credentials.credentials if credentials else ""
    matches = hmac.compare_digest(received.encode(), expected.encode())
    if not expected or not matches:
        raise HTTPException(
            401, "Invalid operator key", headers={"WWW-Authenticate": "Bearer"}
        )
