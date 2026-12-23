#!/usr/bin/env python3
"""
Per-account reverse proxy using only the Python standard library.

Runs ONE proxy per Kaggle account (CLUSTER_ACCOUNT=1..4):
    Account N  ->  localhost:808N  ->  https://ai{N}.883742.xyz
Each proxy reads the account's CURRENT live kernel URL from a central
state file, so the public subdomain never goes stale even after the
kernel restarts and the trycloudflare URL rotates.

Streaming responses (SSE chat completions) are forwarded chunk-by-chunk.

Environment:
    CLUSTER_ACCOUNT   account number 1..4 (default 1)
    CLUSTER_PROJECT   optional project dir (fallback source of url files)
"""
import http.client
import http.server
import os
import ssl
import sys
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent.parent

ACCOUNT = int(os.environ.get("CLUSTER_ACCOUNT", "1"))
LOCAL_PORT = 8080 + ACCOUNT  # acc1->8081, acc2->8082, acc3->8083, acc4->8084
SUBDOMAIN = "ai" if ACCOUNT == 1 else f"ai{ACCOUNT}"

PROJECT = os.environ.get("CLUSTER_PROJECT", "")
PROJECT_PATH = Path(PROJECT) if PROJECT else None

# Central per-account state file (primary source; written by lib/ctr.sh).
STATE_FILE = ROOT / ".tunnel_state" / f"acc{ACCOUNT}.url"

# Fallback location(s) for backward compatibility.
FALLBACKS = []
if PROJECT_PATH:
    FALLBACKS.append(PROJECT_PATH / f"url{ACCOUNT}.txt")
    if ACCOUNT == 1:
        FALLBACKS.append(PROJECT_PATH / "url.txt")
if ACCOUNT == 1:
    FALLBACKS.append(ROOT / "url.txt")
FALLBACKS.append(ROOT / f"url{ACCOUNT}.txt")

_last_target = None


def read_url() -> str:
    for path in [STATE_FILE] + FALLBACKS:
        try:
            if path.exists():
                url = path.read_text().strip()
                if url:
                    return url.rstrip("/")
        except Exception:
            pass
    return ""


def current_target() -> str:
    global _last_target
    url = read_url()
    if url != _last_target:
        _last_target = url
        print(
            f"[Proxy acc{ACCOUNT}] Target updated: "
            f"{url or 'NONE (no live kernel)'}",
            flush=True,
        )
    return url


HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "proxy-connection",
}

STRIP_RESPONSE_HEADERS = HOP_BY_HOP | {
    "content-length",
    "content-encoding",
    "cf-ray",
    "cf-cache-status",
    "server",
    "alt-svc",
    "nel",
    "report-to",
    "x-robots-tag",
}


class ProxyHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        # Keep the tunnel log quiet; only state changes / errors are printed.
        pass

    def _send_text(self, status: int, text: str):
        body = text.encode("utf-8", errors="replace")
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        if self.command != "HEAD":
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass
        self.close_connection = True

    def _read_request_body(self):
        te = (self.headers.get("Transfer-Encoding") or "").lower()
        if "chunked" in te:
            chunks = []
            while True:
                line = self.rfile.readline(65536)
                if not line:
                    break
                size_part = line.split(b";", 1)[0].strip()
                try:
                    size = int(size_part, 16)
                except ValueError:
                    break
                if size == 0:
                    while True:
                        trailer = self.rfile.readline(65536)
                        if trailer in (b"\r\n", b"\n", b""):
                            break
                    break
                chunks.append(self.rfile.read(size))
                self.rfile.read(2)  # trailing CRLF
            return b"".join(chunks)

        content_length = self.headers.get("Content-Length")
        if content_length:
            try:
                length = int(content_length)
            except ValueError:
                return b""
            if length > 0:
                return self.rfile.read(length)
            return b""
        return None

    def _proxy(self):
        target_url = current_target()
        if not target_url:
            self._send_text(
                503,
                f"No target URL configured for this account (acc{ACCOUNT}). "
                "Start a kernel first (./bin/cluster <proj> up) and it will be served here.",
            )
            return

        parsed = urlsplit(target_url)
        scheme = parsed.scheme or "https"
        host = parsed.hostname
        port = parsed.port or (443 if scheme == "https" else 80)
        if not host:
            self._send_text(502, f"Proxy error: invalid upstream URL {target_url!r}")
            return

        base_path = parsed.path.rstrip("/")
        upstream_path = base_path + self.path
        if not upstream_path.startswith("/"):
            upstream_path = "/" + upstream_path

        try:
            body = self._read_request_body()
        except Exception as exc:
            self._send_text(400, f"Proxy error reading request body: {exc}")
            return

        connection_tokens = set()
        for token in (self.headers.get("Connection") or "").split(","):
            token = token.strip().lower()
            if token:
                connection_tokens.add(token)

        headers = {}
        for key, value in self.headers.items():
            lk = key.lower()
            if lk in HOP_BY_HOP or lk in connection_tokens:
                continue
            if lk in ("host", "accept-encoding", "content-length"):
                continue
            headers[key] = value
        headers["Host"] = parsed.netloc
        headers["Accept-Encoding"] = "identity"
        headers["User-Agent"] = f"Mozilla/5.0 cluster/1.0 acc{ACCOUNT}"
        if body is not None:
            headers["Content-Length"] = str(len(body))

        timeout = 1200
        if scheme == "https":
            conn = http.client.HTTPSConnection(
                host,
                port,
                timeout=timeout,
                context=ssl.create_default_context(),
            )
        else:
            conn = http.client.HTTPConnection(host, port, timeout=timeout)

        resp = None
        headers_sent = False
        try:
            conn.putrequest(
                self.command,
                upstream_path,
                skip_host=True,
                skip_accept_encoding=True,
            )
            for key, value in headers.items():
                conn.putheader(key, value)
            conn.endheaders(body)
            resp = conn.getresponse()

            resp_headers = []
            content_type = ""
            for key, value in resp.getheaders():
                if key.lower() in STRIP_RESPONSE_HEADERS:
                    continue
                if key.lower() == "content-type":
                    content_type = value.lower()
                resp_headers.append((key, value))
            is_sse = "text/event-stream" in content_type
            if is_sse:
                existing = {k.lower() for k, _ in resp_headers}
                if "cache-control" not in existing:
                    resp_headers.append(("Cache-Control", "no-cache"))
                if "x-accel-buffering" not in existing:
                    resp_headers.append(("X-Accel-Buffering", "no"))

            self.send_response_only(resp.status, resp.reason or "")
            headers_sent = True
            for key, value in resp_headers:
                self.send_header(key, value)

            no_body_status = (
                self.command == "HEAD"
                or resp.status in (204, 304)
                or 100 <= resp.status < 200
            )
            if no_body_status:
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                return

            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            while True:
                if hasattr(resp, "read1"):
                    chunk = resp.read1(65536)
                else:
                    chunk = resp.read(4096)
                if not chunk:
                    break
                try:
                    self.wfile.write(f"{len(chunk):X}\r\n".encode("ascii"))
                    self.wfile.write(chunk)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    break
            try:
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass

        except Exception as exc:
            print(
                f"[Proxy acc{ACCOUNT}] Error forwarding {self.command} "
                f"{self.path}: {type(exc).__name__}: {exc}",
                flush=True,
            )
            if headers_sent:
                try:
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                except Exception:
                    pass
            else:
                try:
                    self._send_text(502, f"Proxy error: {exc}")
                except Exception:
                    pass
        finally:
            if resp is not None:
                try:
                    resp.close()
                except Exception:
                    pass
            try:
                conn.close()
            except Exception:
                pass

    def do_GET(self):
        self._proxy()

    def do_POST(self):
        self._proxy()

    def do_PUT(self):
        self._proxy()

    def do_PATCH(self):
        self._proxy()

    def do_DELETE(self):
        self._proxy()

    def do_HEAD(self):
        self._proxy()

    def do_OPTIONS(self):
        self._proxy()


def main():
    current_target()
    server = http.server.ThreadingHTTPServer(("0.0.0.0", LOCAL_PORT), ProxyHandler)
    server.daemon_threads = True
    print(
        f"[Proxy acc{ACCOUNT}] Starting on localhost:{LOCAL_PORT} "
        f"(target: {_last_target or 'waiting for account URL'})",
        flush=True,
    )
    print(
        f"[Proxy acc{ACCOUNT}] Listening on http://localhost:{LOCAL_PORT} "
        f"({SUBDOMAIN}.883742.xyz)",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
