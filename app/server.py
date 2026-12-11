"""HTTP 服务: 标准库 http.server, 零第三方依赖。"""

from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from engine import ENGINE, SCALE_MIN, SCALE_MAX

STATIC = Path(__file__).parent / "static"


class Handler(BaseHTTPRequestHandler):
    server_version = "BeamQuota/1.0"

    def log_message(self, fmt, *args):
        pass

    def _send(self, obj, status=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _error(self, msg, status=400):
        self._send({"error": str(msg)}, status)

    def _read_json(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0 or n > 8 * 1024 * 1024:
            raise ValueError("请求体缺失或过大")
        raw = self.rfile.read(n)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        try:
            if path == "/api/health":
                return self._send({"ok": True})
            if path == "/api/config":
                return self._send(ENGINE.snapshot())
            if path == "/api/products":
                return self._send({"products": ENGINE.list_products()})
            if path == "/api/orders":
                return self._send({"orders": ENGINE.list_orders()})
            if path == "/api/limits":
                return self._send({"scale_min": SCALE_MIN, "scale_max": SCALE_MAX})
            # 静态页
            if path in ("/", "/index.html"):
                return self._static("index.html", "text/html; charset=utf-8")
            if path == "/app.js":
                return self._static("app.js", "application/javascript; charset=utf-8")
            if path == "/styles.css":
                return self._static("styles.css", "text/css; charset=utf-8")
            self._error("not found", 404)
        except Exception as e:  # noqa: BLE001
            self._error(e, 500)

    def _static(self, name, ctype):
        f = STATIC / name
        if not f.is_file():
            return self._error("not found", 404)
        body = f.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        try:
            data = self._read_json()
            with ENGINE.lock:
                if path == "/api/config":
                    self._send(ENGINE.reset(
                        data["L"], data["V"], data["D"], data["W"], data["tau"]))
                elif path == "/api/products":
                    self._send(ENGINE.add_product(
                        data["sku"], data["code"], data["quota"]))
                elif path == "/api/delist":
                    self._send(ENGINE.delist(data["sku"]))
                elif path == "/api/quota":
                    self._send(ENGINE.adjust_quota(data["sku"], data["quota"]))
                elif path == "/api/query":
                    self._send(ENGINE.query(data.get("sku")))
                elif path == "/api/trial":
                    self._send(ENGINE.beam_search(data["batch"], data["K"], commit=False))
                elif path == "/api/scale-check":
                    self._send(ENGINE.scale_check(data["batch"], data["K"], float(data["c"])))
                elif path == "/api/commit":
                    self._send(ENGINE.beam_search(data["batch"], data["K"], commit=True))
                elif path == "/api/release":
                    self._send(ENGINE.release(data["order_id"]))
                else:
                    self._error("not found", 404)
        except KeyError as e:
            self._error(f"缺少字段: {e}", 400)
        except (ValueError, TypeError) as e:
            self._error(e, 400)
        except json.JSONDecodeError as e:
            self._error(f"JSON 解析失败: {e}", 400)
        except Exception as e:  # noqa: BLE001
            self._error(e, 500)


def main():
    import os
    port = int(os.environ.get("PORT", "8000"))
    srv = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print(f"beam-quota server listening on :{port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
