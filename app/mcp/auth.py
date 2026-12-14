"""Huawei Cloud APIG V11 request signing for MCP Gateway."""

from app.core.env import ENV_FILE  # noqa: F401

import os
import sys
import threading
import time
from pathlib import Path
from typing import Mapping, Protocol

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SDK_ROOT = (
    PROJECT_ROOT
    / "third_party"
    / "ApiGateway-python-sdk-2.0.7"
)

if not SDK_ROOT.is_dir():
    raise ImportError(f"Huawei APIG SDK not found: {SDK_ROOT}")

if str(SDK_ROOT) not in sys.path:
    sys.path.insert(0, str(SDK_ROOT))

from apig_sdk import signer  # noqa: E402
from huaweicloudsdkcore.auth.credentials import (  # noqa: E402
    MetadataAccessor,
)

DEFAULT_REGION = "cn-southwest-2"
CREDENTIAL_REFRESH_MARGIN_SECONDS = 300


class CredentialProvider(Protocol):
    """Provides AK/SK credentials for APIG signing."""

    def get_credentials(self) -> tuple[str, str, str | None]:
        ...


class LocalCredentialProvider:
    """Read local credentials from environment variables."""

    def get_credentials(self) -> tuple[str, str, str | None]:
        ak = os.getenv("HUAWEICLOUD_SDK_AK")
        sk = os.getenv("HUAWEICLOUD_SDK_SK")
        token = os.getenv("HUAWEICLOUD_SDK_SECURITY_TOKEN")

        if not ak or not sk:
            raise RuntimeError(
                "Missing HUAWEICLOUD_SDK_AK or HUAWEICLOUD_SDK_SK"
            )

        return ak, sk, token


class RuntimeCredentialProvider:
    """Obtain and cache temporary credentials from Runtime Metadata."""

    def __init__(
        self,
        metadata_accessor=None,
        refresh_margin_seconds: int = CREDENTIAL_REFRESH_MARGIN_SECONDS,
    ):
        self._accessor = metadata_accessor or MetadataAccessor()
        self._refresh_margin_seconds = refresh_margin_seconds
        self._credential = None
        self._lock = threading.Lock()

    def get_credentials(self) -> tuple[str, str, str | None]:
        with self._lock:
            now = time.time()

            if (
                self._credential is None
                or self._credential.expire_at is None
                or self._credential.expire_at
                <= now + self._refresh_margin_seconds
            ):
                credential = self._accessor.get_credential()

                if (
                    not credential.access
                    or not credential.secret
                    or not credential.security_token
                    or credential.expire_at is None
                ):
                    raise RuntimeError(
                        "Runtime Metadata returned incomplete credentials"
                    )

                if credential.expire_at <= now:
                    raise RuntimeError(
                        "Runtime Metadata returned expired credentials"
                    )

                self._credential = credential

            return (
                self._credential.access,
                self._credential.secret,
                self._credential.security_token,
            )


def create_credential_provider() -> CredentialProvider:
    """Create the explicitly selected credential provider."""
    mode = os.getenv("ZHIYING_CREDENTIAL_MODE", "local").lower()

    if mode == "local":
        return LocalCredentialProvider()

    if mode == "runtime":
        return RuntimeCredentialProvider()

    raise ValueError(
        "ZHIYING_CREDENTIAL_MODE must be 'local' or 'runtime'"
    )


def _build_signed_headers(
    method: str,
    url: str,
    headers: Mapping[str, str],
    body: str | bytes = b"",
    credential_provider: CredentialProvider | None = None,
) -> dict[str, str]:
    """Build APIG V11 signed headers for one HTTP request."""
    if not method or not url:
        raise ValueError("method and url are required")

    if not isinstance(body, (str, bytes)):
        raise TypeError("body must be str or bytes")

    provider = credential_provider or create_credential_provider()
    ak, sk, security_token = provider.get_credentials()

    request_headers = dict(headers)

    # Remove stale authorization and date values before signing.
    for name in (
        "Authorization",
        "authorization",
        "X-Sdk-Date",
        "x-sdk-date",
    ):
        request_headers.pop(name, None)

    request_headers["X-Sdk-Content-Sha256"] = "UNSIGNED-PAYLOAD"

    if security_token:
        request_headers["X-Security-Token"] = security_token
    else:
        request_headers.pop("X-Security-Token", None)
        request_headers.pop("x-security-token", None)

    region = os.getenv("HUAWEICLOUD_REGION", DEFAULT_REGION)

    v11_signer = signer.Signer(
        algorithm=signer.V11_HMAC_SHA256,
        region_id=region,
    )
    v11_signer.Key = ak
    v11_signer.Secret = sk

    request_body = body.decode("utf-8") if isinstance(body, bytes) else body

    request = signer.HttpRequest(
        method,
        url,
        request_headers,
        request_body,
    )
    v11_signer.Sign(request)

    return dict(request.headers)


def sign_mcp_request(
    method: str,
    url: str,
    headers: Mapping[str, str],
    body: str | bytes = b"",
) -> dict[str, str]:
    """Sign a request and return its complete headers."""
    return _build_signed_headers(method, url, headers, body)


class HuaweiAPIGAuth(httpx.Auth):
    """Sign every outgoing MCP HTTP request using APIG V11."""

    requires_request_body = True

    def __init__(
        self,
        credential_provider: CredentialProvider | None = None,
    ):
        self.credential_provider = (
            credential_provider or create_credential_provider()
        )

    async def async_auth_flow(self, request: httpx.Request):
        await request.aread()

        signed_headers = _build_signed_headers(
            method=request.method,
            url=str(request.url),
            headers=request.headers,
            body=request.content,
            credential_provider=self.credential_provider,
        )

        # Replace headers only after the complete request has been signed.
        request.headers.clear()
        request.headers.update(signed_headers)

        yield request
