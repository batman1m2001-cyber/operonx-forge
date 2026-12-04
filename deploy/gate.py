"""Password gate in front of `forge ui`, for forge.operonx.dev.

forge ui has no login and listens on 127.0.0.1:8765 only. This gate listens on
127.0.0.1:8770 (the Cloudflare tunnel points here), asks for HTTP Basic auth
(any user name, password = FORGE_UI_PASSWORD from Infisical) and forwards
the request to forge ui with the Host header forge ui expects.
"""
import hmac
import http.client
import os
import sys
import time
from collections import defaultdict, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from base64 import b64decode

LISTEN = ("127.0.0.1", 8770)
UPSTREAM = ("127.0.0.1", 8765)
PASSWORD = os.environ.get("FORGE_UI_PASSWORD", "")
MAX_FAILS, WINDOW = 10, 15 * 60  # per client IP
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te",
       "trailers", "transfer-encoding", "upgrade", "host", "authorization", "content-length"}

if len(PASSWORD) < 16:
    sys.exit("FORGE_UI_PASSWORD is missing or shorter than 16 characters; refusing to start")

fails: dict[str, deque] = defaultdict(deque)


class Gate(BaseHTTPRequestHandler):
    server_version = "forge-gate"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _client(self) -> str:
        return self.headers.get("CF-Connecting-IP") or self.client_address[0]

    def _plain(self, code: int, text: str, extra: dict | None = None) -> None:
        body = text.encode()
        self.send_response(code)
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _authorized(self) -> bool:
        h = self.headers.get("Authorization", "")
        if not h.startswith("Basic "):
            return False
        try:
            _, _, given = b64decode(h[6:]).decode().partition(":")
        except Exception:
            return False
        return hmac.compare_digest(given.encode(), PASSWORD.encode())

    def _handle(self) -> None:
        ip, now = self._client(), time.time()
        q = fails[ip]
        while q and now - q[0] > WINDOW:
            q.popleft()
        if len(q) >= MAX_FAILS:
            return self._plain(429, "Too many wrong passwords; try again later.")
        if not self._authorized():
            if "Authorization" in self.headers:
                q.append(now)
                time.sleep(1)
            return self._plain(401, "Password required.", {"WWW-Authenticate": 'Basic realm="forge", charset="UTF-8"'})
        q.clear()
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n else None
        headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
        headers["Host"] = f"{UPSTREAM[0]}:{UPSTREAM[1]}"
        try:
            conn = http.client.HTTPConnection(*UPSTREAM, timeout=300)
            conn.request(self.command, self.path, body=body, headers=headers)
            r = conn.getresponse()
            data = r.read()
        except OSError:
            return self._plain(502, "forge ui is not running.")
        self.send_response(r.status)
        for k, v in r.getheaders():
            if k.lower() not in HOP:
                self.send_header(k, v)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
        conn.close()

    do_GET = do_POST = do_HEAD = _handle


if __name__ == "__main__":
    ThreadingHTTPServer(LISTEN, Gate).serve_forever()
