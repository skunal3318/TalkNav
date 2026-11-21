"""Tiny HTTP server for the TalkNav chat UI (standard library only).

Transport-agnostic: the ROS web node and the no-ROS demo both plug in callables.
  GET  /             chat + map page
  GET  /api/world    building geometry (once)
  GET  /api/state    robot, plan steps, semantic map, chat transcript
  POST /api/command  {"text": "find the toolbox"}
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable

PAGE = Path(__file__).with_name("index.html")


class ChatServer:
    def __init__(self, world_data: dict, get_state: Callable[[], dict],
                 send_command: Callable[[str], dict], host: str = "0.0.0.0", port: int = 8090):
        outer = self
        self.world_data, self.get_state, self.send_command = world_data, get_state, send_command

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, code, body: bytes, ctype="application/json"):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path in ("/", "/index.html"):
                    self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
                elif self.path == "/api/world":
                    self._send(200, json.dumps(outer.world_data).encode())
                elif self.path == "/api/state":
                    self._send(200, json.dumps(outer.get_state()).encode())
                else:
                    self._send(404, b'{"error": "not found"}')

            def do_POST(self):
                if self.path != "/api/command":
                    self._send(404, b'{"error": "not found"}')
                    return
                try:
                    data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                    self._send(200, json.dumps(outer.send_command(str(data.get("text", "")))).encode())
                except Exception as e:  # report to the page, never crash the server
                    self._send(400, json.dumps({"ok": False, "message": str(e)}).encode())

        self.httpd = ThreadingHTTPServer((host, port), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self.httpd.shutdown()
