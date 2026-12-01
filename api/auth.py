import hmac
import os

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer


bearer_token = HTTPBearer(auto_error=False)


def require_admin(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_token),
) -> None:
    expected_token = os.getenv("FACTORYEYE_ADMIN_TOKEN")
    if not expected_token:
        raise HTTPException(status_code=503, detail="Administrator access is unavailable.")

    if credentials is None or not hmac.compare_digest(
        credentials.credentials.encode("utf-8"), expected_token.encode("utf-8")
    ):
        raise HTTPException(
            status_code=401,
            detail="A valid administrator bearer token is required.",
            headers={"WWW-Authenticate": "Bearer"},
        )
