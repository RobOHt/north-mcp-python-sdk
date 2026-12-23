"""Tests for per-issuer OIDC/JWKS caching and non-blocking verification."""

import asyncio
from base64 import b64encode
import http.server
import json
import threading
import time

from asgi_lifespan import LifespanManager
from cryptography.hazmat.primitives.asymmetric import rsa
import httpx
import jwt
from jwt import algorithms
import pytest

from north_mcp_python_sdk import NorthMCPServer
from north_mcp_python_sdk.auth import AuthHeaderTokens, NorthAuthBackend

_KEY_1 = rsa.generate_private_key(public_exponent=65537, key_size=2048)
_KEY_2 = rsa.generate_private_key(public_exponent=65537, key_size=2048)


def _jwk_for(key: rsa.RSAPrivateKey, kid: str) -> dict[str, str]:
    jwk = json.loads(algorithms.RSAAlgorithm.to_jwk(key.public_key()))
    return {**jwk, "kid": kid, "alg": "RS256"}


class _LocalOIDCIssuer:
    def __init__(self, *, delay: float = 0.0) -> None:
        self.delay = delay
        self.counts = {"openid": 0, "jwks": 0}
        self._lock = threading.Lock()
        self.jwks: list[dict[str, str]] = [_jwk_for(_KEY_1, "key-1")]
        fixture = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if fixture.delay:
                    time.sleep(fixture.delay)
                if self.path == "/.well-known/openid-configuration":
                    with fixture._lock:
                        fixture.counts["openid"] += 1
                    body = {
                        "issuer": fixture.url,
                        "jwks_uri": f"{fixture.url}/keys",
                    }
                elif self.path == "/keys":
                    with fixture._lock:
                        fixture.counts["jwks"] += 1
                        keys = list(fixture.jwks)
                    body = {"keys": keys}
                else:
                    self.send_error(404)
                    return
                payload = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format: str, *args: object) -> None:
                pass

        self.server = http.server.ThreadingHTTPServer(
            ("127.0.0.1", 0), Handler
        )
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(
            target=self.server.serve_forever, daemon=True
        )
        self.thread.start()

    def sign(
        self,
        *,
        key: rsa.RSAPrivateKey = _KEY_1,
        kid: str = "key-1",
        email: str = "user@example.com",
    ) -> str:
        return jwt.encode(
            {"iss": self.url, "email": email, "exp": time.time() + 300},
            key,
            algorithm="RS256",
            headers={"kid": kid},
        )

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def oidc_issuer():
    issuer = _LocalOIDCIssuer()
    try:
        yield issuer
    finally:
        issuer.close()


@pytest.mark.asyncio
async def test_trusted_issuer_caches_discovery_and_jwks_across_requests(
    oidc_issuer: _LocalOIDCIssuer,
) -> None:
    token = oidc_issuer.sign()
    bearer_payload = AuthHeaderTokens(user_id_token=token).model_dump_json()
    bearer_header = f"Bearer {b64encode(bearer_payload.encode()).decode()}"

    server = NorthMCPServer(
        name="cache-test", trusted_issuers=[oidc_issuer.url]
    )
    app = server.http_app(transport="streamable-http")

    async with LifespanManager(app) as manager:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=manager.app),
            base_url="http://mcptest.local",
        ) as client:
            for i in range(5):
                headers = (
                    {"X-North-ID-Token": token}
                    if i % 2 == 0
                    else {"Authorization": bearer_header}
                )
                response = await client.post(
                    "/mcp",
                    headers={
                        **headers,
                        "Accept": "application/json, text/event-stream",
                    },
                    json={
                        "jsonrpc": "2.0",
                        "id": i + 1,
                        "method": "initialize",
                        "params": {
                            "protocolVersion": "2024-11-05",
                            "capabilities": {},
                            "clientInfo": {"name": "test", "version": "1.0"},
                        },
                    },
                )
                assert response.status_code == 200

    assert oidc_issuer.counts == {"openid": 1, "jwks": 1}


@pytest.mark.asyncio
async def test_concurrent_requests_coalesce_cold_issuer_fetches() -> None:
    issuer = _LocalOIDCIssuer(delay=0.1)
    try:
        token = issuer.sign()
        server = NorthMCPServer(
            name="singleflight-test", trusted_issuers=[issuer.url]
        )
        app = server.http_app(transport="streamable-http")

        async with LifespanManager(app) as manager:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=manager.app),
                base_url="http://mcptest.local",
            ) as client:

                async def send_req(idx: int) -> int:
                    r = await client.post(
                        "/mcp",
                        headers={
                            "X-North-ID-Token": token,
                            "Accept": "application/json, text/event-stream",
                        },
                        json={
                            "jsonrpc": "2.0",
                            "id": idx,
                            "method": "initialize",
                            "params": {
                                "protocolVersion": "2024-11-05",
                                "capabilities": {},
                                "clientInfo": {
                                    "name": "test",
                                    "version": "1.0",
                                },
                            },
                        },
                    )
                    return r.status_code

                statuses = await asyncio.gather(
                    *(send_req(i) for i in range(8))
                )
                assert statuses == [200] * 8

        assert issuer.counts == {"openid": 1, "jwks": 1}
    finally:
        issuer.close()


def test_jwks_cache_refreshes_after_ttl_expiry(
    oidc_issuer: _LocalOIDCIssuer,
) -> None:
    backend = NorthAuthBackend(
        trusted_issuers=[oidc_issuer.url], jwks_cache_ttl=0.15
    )
    token = oidc_issuer.sign()

    backend._verify_token_signature_from_issuer(
        raw_token=token, issuer=oidc_issuer.url
    )
    backend._verify_token_signature_from_issuer(
        raw_token=token, issuer=oidc_issuer.url
    )
    assert oidc_issuer.counts == {"openid": 1, "jwks": 1}

    time.sleep(0.2)
    backend._verify_token_signature_from_issuer(
        raw_token=token, issuer=oidc_issuer.url
    )
    assert oidc_issuer.counts == {"openid": 2, "jwks": 2}


def test_jwks_key_rotation_refreshes_on_unknown_kid(
    oidc_issuer: _LocalOIDCIssuer,
) -> None:
    backend = NorthAuthBackend(trusted_issuers=[oidc_issuer.url])
    token_1 = oidc_issuer.sign(key=_KEY_1, kid="key-1")
    backend._verify_token_signature_from_issuer(
        raw_token=token_1, issuer=oidc_issuer.url
    )
    assert oidc_issuer.counts == {"openid": 1, "jwks": 1}

    oidc_issuer.jwks = [_jwk_for(_KEY_1, "key-1"), _jwk_for(_KEY_2, "key-2")]
    token_2 = oidc_issuer.sign(key=_KEY_2, kid="key-2")
    backend._verify_token_signature_from_issuer(
        raw_token=token_2, issuer=oidc_issuer.url
    )
    assert oidc_issuer.counts == {"openid": 1, "jwks": 2}


@pytest.mark.asyncio
async def test_health_check_stays_responsive_during_slow_issuer_fetch() -> (
    None
):
    issuer = _LocalOIDCIssuer(delay=0.35)
    try:
        token = issuer.sign()
        server = NorthMCPServer(
            name="health-nonblocking-test", trusted_issuers=[issuer.url]
        )
        app = server.http_app(transport="streamable-http")

        async with LifespanManager(app) as manager:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=manager.app),
                base_url="http://mcptest.local",
            ) as client:

                async def call_mcp() -> tuple[int, float]:
                    r = await client.post(
                        "/mcp",
                        headers={
                            "X-North-ID-Token": token,
                            "Accept": "application/json, text/event-stream",
                        },
                        json={
                            "jsonrpc": "2.0",
                            "id": 1,
                            "method": "initialize",
                            "params": {
                                "protocolVersion": "2024-11-05",
                                "capabilities": {},
                                "clientInfo": {
                                    "name": "test",
                                    "version": "1.0",
                                },
                            },
                        },
                    )
                    return r.status_code, time.perf_counter() - t_start

                async def call_health() -> tuple[int, str, float]:
                    await asyncio.sleep(0.05)
                    r = await client.get("/health")
                    return r.status_code, r.text, time.perf_counter() - t_start

                t_start = time.perf_counter()
                (
                    (mcp_status, mcp_elapsed),
                    (
                        health_status,
                        health_body,
                        health_elapsed,
                    ),
                ) = await asyncio.gather(call_mcp(), call_health())

        assert mcp_status == 200
        assert mcp_elapsed >= 0.65
        assert health_status == 200
        assert health_body == "OK"
        # Health probe must finish while the slow ~0.7s OIDC+JWKS fetch is still in flight.
        assert health_elapsed < 0.25
    finally:
        issuer.close()
