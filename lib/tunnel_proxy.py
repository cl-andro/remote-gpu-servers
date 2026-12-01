#!/usr/bin/env python3
"""
Per-account reverse proxy using asyncio/aiohttp.

Runs ONE proxy per Kaggle account (CLUSTER_ACCOUNT=1..4):
    Account N  ->  localhost:808N  ->  https://ai{N}.883742.xyz
Each proxy reads the account's CURRENT live kernel URL from a central
state file and auto-reloads when it changes, so the public subdomain
never goes stale even after the kernel restarts and the trycloudflare
URL rotates.

Environment:
    CLUSTER_ACCOUNT   account number 1..4 (default 1)
    CLUSTER_PROJECT   optional project dir (fallback source of url files)
"""
import os
import sys
import asyncio
from pathlib import Path
from urllib.parse import urljoin, urlparse

try:
    from aiohttp import web, ClientSession, ClientTimeout
except ImportError:
    print("Installing aiohttp...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "aiohttp", "--break-system-packages"])
    from aiohttp import web, ClientSession, ClientTimeout

ROOT = Path(__file__).resolve().parent.parent

ACCOUNT = int(os.environ.get("CLUSTER_ACCOUNT", "1"))
LOCAL_PORT = 8080 + ACCOUNT  # acc1->8081, acc2->8082, acc3->8083, acc4->8084
SUBDOMAIN = "ai" if ACCOUNT == 1 else f"ai{ACCOUNT}"

PROJECT = os.environ.get("CLUSTER_PROJECT", "")
if PROJECT:
    PROJECT_PATH = Path(PROJECT)
else:
    PROJECT_PATH = None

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


class TunnelProxy:
    def __init__(self):
        self.target_url = None
        self.session = None
        self.runner = None

    def _read_url(self) -> str:
        for path in [STATE_FILE] + FALLBACKS:
            try:
                if path.exists():
                    url = path.read_text().strip()
                    if url:
                        return url.rstrip("/")
            except Exception:
                pass
        return ""

    async def update_target(self):
        try:
            url = self._read_url()
            if url != self.target_url:
                self.target_url = url or None
                print(f"[Proxy acc{ACCOUNT}] Target updated: {self.target_url or 'NONE (no live kernel)'}", flush=True)
        except Exception as e:
            print(f"[Proxy acc{ACCOUNT}] Error reading URL file: {e}", flush=True)

    async def watch_url_file(self):
        last_state = None
        while True:
            try:
                if STATE_FILE.exists():
                    mtime = STATE_FILE.stat().st_mtime
                else:
                    mtime = None
                if mtime != last_state:
                    last_state = mtime
                    await self.update_target()
            except Exception:
                await self.update_target()
            await asyncio.sleep(2)

    async def handle_request(self, request):
        await self.update_target()
        if not self.target_url:
            return web.Response(
                text=f"No target URL configured for this account (acc{ACCOUNT}). "
                     "Start a kernel first (./bin/cluster <proj> up) and it will be served here.",
                status=503,
            )

        target = urljoin(self.target_url + "/", request.path.lstrip("/"))
        parsed_target = urlparse(self.target_url)

        headers = dict(request.headers)
        for h in ["host", "connection", "upgrade", "proxy-connection", "transfer-encoding", "accept-encoding"]:
            headers.pop(h, None)
        headers["Host"] = parsed_target.netloc
        headers["Accept-Encoding"] = "identity"
        headers["User-Agent"] = f"Mozilla/5.0 cluster/1.0 acc{ACCOUNT}"

        body = await request.read()

        if self.session is None:
            self.session = ClientSession(timeout=ClientTimeout(total=300))

        try:
            async with self.session.request(
                method=request.method,
                url=target,
                headers=headers,
                data=body,
                allow_redirects=False,
            ) as resp:
                resp_headers = {}
                for k, v in resp.headers.items():
                    if k.lower() not in ["transfer-encoding", "connection", "content-encoding", "content-length"]:
                        resp_headers[k] = v
                # STREAM the response through (SSE / chat completions) instead of
                # buffering it all: buffering until resp.read() completes means
                # opencode sees the WHOLE reply (incl. the thinking block) only
                # after generation finishes. Streaming forwards tokens live.
                resp_stream = web.StreamResponse(status=resp.status, headers=resp_headers)
                await resp_stream.prepare(request)
                async for chunk in resp.content.iter_chunked(4096):
                    await resp_stream.write(chunk)
                await resp_stream.write_eof()
                return resp_stream
        except asyncio.TimeoutError:
            print(f"[Proxy acc{ACCOUNT}] Timeout forwarding to {target}", flush=True)
            return web.Response(text="Proxy error: upstream timeout", status=504)
        except Exception as e:
            print(f"[Proxy acc{ACCOUNT}] Error: {type(e).__name__}: {e}", flush=True)
            return web.Response(text=f"Proxy error: {e}", status=502)

    async def start(self):
        await self.update_target()
        print(f"[Proxy acc{ACCOUNT}] Starting on localhost:{LOCAL_PORT} (target: {self.target_url or 'waiting for account URL'})", flush=True)

        app = web.Application()
        app.router.add_route("*", "/{tail:.*}", self.handle_request)

        self.runner = web.AppRunner(app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "0.0.0.0", LOCAL_PORT)
        await site.start()

        print(f"[Proxy acc{ACCOUNT}] Listening on http://localhost:{LOCAL_PORT} ({SUBDOMAIN}.883742.xyz)", flush=True)

        watcher = asyncio.create_task(self.watch_url_file())

        try:
            await asyncio.Event().wait()
        finally:
            watcher.cancel()
            if self.session:
                await self.session.close()
            if self.runner:
                await self.runner.cleanup()


async def main():
    proxy = TunnelProxy()
    await proxy.start()


if __name__ == "__main__":
    asyncio.run(main())
