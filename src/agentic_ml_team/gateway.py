"""The only way out of a sandbox that may reach a few hosts. Standard library only: the Docker
backend passes this file's source to ``python -c`` in two small containers next to the job.

- ``relay`` has no network. The job shares its loopback interface, the only one it has, and
  finds an HTTP proxy there. The relay passes connections on through a Unix socket.
- ``proxy`` has a network but is not reachable from the job except through that socket. It
  only opens HTTPS connections to the allowed hosts, and prints what it blocks.

So code that ignores the proxy settings has no route to anything, including a DNS server.
"""

import asyncio
import os
import ssl
import sys

SOCKET = "/gateway/proxy.sock"
PORT = 3128
READY = "ready"
BLOCKED = "Blocked network access: "
_MAX_REPORTED = 100
_MAX_HELLO = 64 * 1024

_reported: set[str] = set()


def report(what: str) -> None:
    """Print each blocked target once, up to a limit, as the job controls the text."""
    line = ascii(what[:200])[1:-1]
    if line not in _reported and len(_reported) < _MAX_REPORTED:
        _reported.add(line)
        print(BLOCKED + line, flush=True)


async def copy(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while data := await reader.read(64 * 1024):
            writer.write(data)
            await writer.drain()
        writer.write_eof()
    except OSError:
        writer.close()


async def join(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    far_reader: asyncio.StreamReader,
    far_writer: asyncio.StreamWriter,
) -> None:
    try:
        await asyncio.gather(copy(reader, far_writer), copy(far_reader, writer))
    finally:
        far_writer.close()


async def read_hello(reader: asyncio.StreamReader) -> tuple[bytes, str | None]:
    """Read the start of a TLS connection, and the host name it asks for."""
    names: list[str | None] = []

    def stop(_socket: object, name: str | None, _context: object) -> int:
        names.append(name)
        return ssl.ALERT_DESCRIPTION_HANDSHAKE_FAILURE

    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.sni_callback = stop
    incoming = ssl.MemoryBIO()
    tls = context.wrap_bio(incoming, ssl.MemoryBIO(), server_side=True)
    hello = b""
    while not names and len(hello) < _MAX_HELLO:
        data = await reader.read(64 * 1024)
        if not data:
            break
        hello += data
        incoming.write(data)
        try:
            tls.do_handshake()
        except ssl.SSLWantReadError:
            continue
        except ssl.SSLError:
            break
    return hello, names[0] if names else None


async def connect(
    hosts: frozenset[str], reader: asyncio.StreamReader, writer: asyncio.StreamWriter
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter] | None:
    """Answer a proxy request, and return the connection to the host if it is allowed."""
    head = await reader.readuntil(b"\r\n\r\n")
    method, _, rest = head.decode("latin-1").partition(" ")
    target = rest.split(" ")[0]
    host, _, port = target.partition(":")
    if method != "CONNECT" or host not in hosts or port != "443":
        report(target)
        writer.write(b"HTTP/1.1 403 Blocked by the sandbox\r\nContent-Length: 0\r\n\r\n")
        return None
    writer.write(b"HTTP/1.1 200 OK\r\n\r\n")
    # Hosts share servers with others, so naming another host here could reach that one.
    hello, name = await read_hello(reader)
    if name != host:
        report(f"{name or 'an unnamed host'} through {host}")
        return None
    far_reader, far_writer = await asyncio.open_connection(host, 443, happy_eyeballs_delay=0.25)
    far_writer.write(hello)
    return far_reader, far_writer


async def proxy(hosts: frozenset[str]) -> None:
    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            async with asyncio.timeout(60):
                connection = await connect(hosts, reader, writer)
            if connection is not None:
                await join(reader, writer, *connection)
        except (OSError, EOFError, ValueError, asyncio.LimitOverrunError):
            pass  # A failed or malformed connection; the job sees it close.
        finally:
            writer.close()

    if os.path.exists(SOCKET):
        os.unlink(SOCKET)  # Left by an earlier start of this container.
    server = await asyncio.start_unix_server(handle, SOCKET)
    await server.serve_forever()


async def relay() -> None:
    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            await join(reader, writer, *await asyncio.open_unix_connection(SOCKET))
        except OSError:
            pass  # The job sees the connection close.
        finally:
            writer.close()

    while not os.path.exists(SOCKET):
        await asyncio.sleep(0.05)
    server = await asyncio.start_server(handle, "127.0.0.1", PORT)
    print(READY, flush=True)
    await server.serve_forever()


if __name__ == "__main__":
    role, *allowed = sys.argv[1:]
    asyncio.run(relay() if role == "relay" else proxy(frozenset(allowed)))
