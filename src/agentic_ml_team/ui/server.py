"""The dashboard's web server: the API, the built app, and who may use them.

The server listens on 127.0.0.1 only. Other programs and web pages on this computer can still reach
that, so every request to the API needs the key that ``mlteam ui`` made when it started and gave
only to the user's browser. The app sends it in a header, which a page from another origin cannot.
Besides that, the request must name this server as its host, so that no other name can be pointed
at it, and a write must come from this server's own pages.
"""

import hmac
import mimetypes
import socket
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path

import psycopg
import uvicorn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from sqlalchemy.exc import OperationalError, ProgrammingError
from starlette.datastructures import Headers, MutableHeaders
from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from agentic_ml_team.errors import NO_POSTGRES, OLD_SCHEMA, MlteamError
from agentic_ml_team.schema import SchemaError
from agentic_ml_team.ui import reads, writes
from agentic_ml_team.ui.launcher import BusyError, Commands

HOST = "127.0.0.1"
KEY_HEADER = "x-mlteam-key"
NO_KEY = "This page needs the link that `mlteam ui` opens. Run it again for a new one."

# The page loads nothing from elsewhere, and no other page can show it in a frame. Monaco and React
# Flow set styles from code, and Monaco runs its worker from a file of this server.
_POLICY = (
    "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; font-src 'self' data:; connect-src 'self'; worker-src 'self' blob:; "
    "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)
_HEADERS = {
    "content-security-policy": _POLICY,
    "x-content-type-options": "nosniff",
    "referrer-policy": "no-referrer",
    "cross-origin-resource-policy": "same-origin",
    "cross-origin-opener-policy": "same-origin",
}
# Windows lets any program change what its registry says of these, and a browser refuses a script of
# another type.
_TYPES = {
    ".js": "text/javascript", ".css": "text/css", ".html": "text/html", ".svg": "image/svg+xml",
    ".woff2": "font/woff2", ".ttf": "font/ttf", ".json": "application/json",
}  # fmt: skip
_READS = ("GET", "HEAD")


class Guard:
    """Refuses a request before anything of the API sees it."""

    def __init__(self, app: ASGIApp, *, key: str, port: int) -> None:
        self._app = app
        self._key = key.encode()
        self._hosts = {f"{HOST}:{port}", f"localhost:{port}"}

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            await self._app(scope, receive, send)
            return
        if scope["type"] != "http":
            return  # There are no web sockets.

        async def sent(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                for name, value in _HEADERS.items():
                    headers[name] = value
                if scope["path"].startswith("/api/"):
                    headers["cache-control"] = "no-store"
            await send(message)

        refused = self._refuse(scope)
        if refused is None:
            await self._app(scope, receive, sent)
        else:
            code, why = refused
            await JSONResponse({"error": why}, code)(scope, receive, sent)

    def _refuse(self, scope: Scope) -> tuple[int, str] | None:
        headers = Headers(scope=scope)
        host = headers.get("host", "")
        if host not in self._hosts:
            return 403, "This server answers only to its own address."
        if not scope["path"].startswith("/api/"):
            return None  # The app itself, which has nothing of the user's.
        given = next((v for k, v in scope["headers"] if k == KEY_HEADER.encode()), b"")
        if not self._key or not hmac.compare_digest(self._key, given):
            return 401, NO_KEY
        if scope["method"] not in _READS and headers.get("origin") != f"http://{host}":
            return 403, "Only the dashboard's own pages may change something."
        return None


def create_app(*, key: str, port: int, commands: Commands, app_dir: Path) -> FastAPI:
    """``app_dir`` has the built app. Without a key, the API refuses everything."""
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.include_router(reads.router(commands), prefix="/api")
    app.include_router(writes.router(commands), prefix="/api")
    _explain_errors(app)
    root = app_dir.resolve()

    @app.api_route("/api/{path:path}", methods=["GET", "POST"])
    def no_such(path: str) -> Response:
        raise HTTPException(404, "There is no such address.")

    @app.get("/{path:path}")
    def page(path: str) -> Response:
        """A file of the app, or the app itself, which knows its own addresses."""
        file = (root / path).resolve()
        if path and file.is_relative_to(root) and file.is_file():
            kind = _TYPES.get(file.suffix) or mimetypes.guess_type(file.name)[0]
            kept = "public, max-age=31536000, immutable" if path.startswith("assets/") else None
            return FileResponse(
                file,
                media_type=kind,
                headers={"cache-control": kept or "no-cache"},
            )
        if path.startswith("assets/"):
            raise HTTPException(404, "There is no such file.")
        return FileResponse(
            root / "index.html", media_type="text/html", headers={"cache-control": "no-cache"}
        )

    app.add_middleware(Guard, key=key, port=port)
    return app


def _explain_errors(app: FastAPI) -> None:
    """Every error is a message that the user can act on. The next request tries again."""

    def said(code: int, why: str) -> JSONResponse:
        return JSONResponse({"error": why}, code)

    def handler(
        code: int, why: Callable[[Exception], str]
    ) -> Callable[[Request, Exception], Awaitable[Response]]:
        async def handle(_: Request, error: Exception) -> Response:
            return said(code, why(error))

        return handle

    def http_error(error: Exception) -> str:
        return str(error.detail) if isinstance(error, HTTPException) else str(error)

    def invalid(error: Exception) -> str:
        assert isinstance(error, RequestValidationError)
        found = [
            f"{' '.join(str(part) for part in one['loc'][1:])}: {one['msg']}"
            for one in error.errors()
        ]
        return f"Not done. {'; '.join(found)}"

    async def http(_: Request, error: Exception) -> Response:
        code = error.status_code if isinstance(error, HTTPException) else 500
        return said(code, http_error(error))

    app.add_exception_handler(HTTPException, http)
    app.add_exception_handler(RequestValidationError, handler(422, invalid))
    for lost in (OperationalError, psycopg.OperationalError):
        app.add_exception_handler(lost, handler(503, lambda _: NO_POSTGRES))
    app.add_exception_handler(ProgrammingError, handler(503, lambda _: OLD_SCHEMA))
    app.add_exception_handler(SchemaError, handler(503, str))
    app.add_exception_handler(writes.UnconfirmedError, handler(428, str))
    app.add_exception_handler(BusyError, handler(409, lambda error: f"Not done: {error}"))
    app.add_exception_handler(MlteamError, handler(400, lambda error: f"Not done: {error}"))


def listen(port: int) -> socket.socket:
    """Take the port before the link is opened, or the key could go to another program's server."""
    sock = socket.socket()
    if sys.platform == "win32":  # There, another program could otherwise share the port.
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
    else:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind((HOST, port))
    except OSError:
        sock.close()
        raise MlteamError(
            f"port {port} is in use, maybe by another mlteam ui. Pick another with --port"
        ) from None
    return sock


def serve(app: FastAPI, sock: socket.socket) -> None:
    """Until Ctrl+C. Nothing is logged of a request, as an address could have private names."""
    config = uvicorn.Config(
        app, log_level="warning", access_log=False, server_header=False, ws="none"
    )
    uvicorn.Server(config).run(sockets=[sock])
