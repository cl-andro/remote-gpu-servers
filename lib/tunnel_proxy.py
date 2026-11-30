#!/usr/bin/env python3
"""
Simple async reverse proxy using asyncio/aiohttp.
Forwards localhost:8081 -> current Kaggle tunnel URL (from url.txt).
Auto-reloads when url.txt changes.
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
PROJECT = os.environ.get("CLUSTER_PROJECT", "")
if PROJECT:
    URL_FILE = Path(PROJECT) / "url.txt"
else:
    URL_FILE = ROOT / "url.txt"

LOCAL_PORT = 8081  # Changed from 8080 to avoid conflict

class TunnelProxy:
    def __init__(self):
        self.target_url = None
        self.session = None
        self.runner = None
        
    async def update_target(self):
        try:
            if URL_FILE.exists():
                url = URL_FILE.read_text().strip()
                if url:
                    url = url.rstrip("/")
                    if url != self.target_url:
                        self.target_url = url
                        print(f"[Proxy] Target updated: {self.target_url}", flush=True)
        except Exception as e:
            print(f"[Proxy] Error reading URL file: {e}", flush=True)
            
    async def watch_url_file(self):
        last_mtime = 0
        while True:
            try:
                if URL_FILE.exists():
                    mtime = URL_FILE.stat().st_mtime
                    if mtime != last_mtime:
                        last_mtime = mtime
                        await self.update_target()
            except Exception:
                pass
            await asyncio.sleep(2)
            
    async def handle_request(self, request):
        await self.update_target()
        if not self.target_url:
            return web.Response(text="No target URL configured", status=503)
            
        target = urljoin(self.target_url + "/", request.path.lstrip("/"))
        parsed_target = urlparse(self.target_url)
        
        headers = dict(request.headers)
        for h in ["host", "connection", "upgrade", "proxy-connection", "transfer-encoding", "accept-encoding"]:
            headers.pop(h, None)
        headers["Host"] = parsed_target.netloc
        headers["Accept-Encoding"] = "identity"
        headers["User-Agent"] = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) cluster/1.0"
        
        body = await request.read()
        
        if self.session is None:
            self.session = ClientSession(timeout=ClientTimeout(total=300))
            
        try:
            async with self.session.request(
                method=request.method,
                url=target,
                headers=headers,
                data=body,
                allow_redirects=False
            ) as resp:
                resp_body = await resp.read()
                resp_headers = {}
                for k, v in resp.headers.items():
                    if k.lower() not in ["transfer-encoding", "connection", "content-encoding", "content-length"]:
                        resp_headers[k] = v
                return web.Response(body=resp_body, status=resp.status, headers=resp_headers)
        except asyncio.TimeoutError:
            print(f"[Proxy] Timeout forwarding to {target}", flush=True)
            return web.Response(text="Proxy error: upstream timeout", status=504)
        except Exception as e:
            print(f"[Proxy] Error: {type(e).__name__}: {e}", flush=True)
            return web.Response(text=f"Proxy error: {e}", status=502)
            
    async def start(self):
        await self.update_target()
        if not self.target_url:
            print(f"[Proxy] Waiting for {URL_FILE}...", flush=True)
            while not self.target_url:
                await asyncio.sleep(2)
                await self.update_target()
                
        print(f"[Proxy] Starting on localhost:{LOCAL_PORT} -> {self.target_url}", flush=True)
        
        app = web.Application()
        app.router.add_route("*", "/{tail:.*}", self.handle_request)
        
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "0.0.0.0", LOCAL_PORT)
        await site.start()
        
        print(f"[Proxy] Listening on http://localhost:{LOCAL_PORT}", flush=True)
        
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
