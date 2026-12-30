"""Preview site/ as Cloudflare Pages serves it: /methods is methods.html, _headers applies."""

from __future__ import annotations

import functools
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SITE = Path(__file__).resolve().parents[1] / "site"


def load_rules() -> list[tuple[str, list[tuple[str, str]]]]:
    rules: list[tuple[str, list[tuple[str, str]]]] = []
    for line in (SITE / "_headers").read_text(encoding="utf-8").splitlines():
        if line.startswith("/"):
            rules.append((line.strip(), []))
        elif line.strip():
            key, value = line.strip().split(":", 1)
            rules[-1][1].append((key, value.strip()))
    return rules


class Handler(SimpleHTTPRequestHandler):
    def translate_path(self, path: str) -> str:
        found = Path(super().translate_path(path))
        if not found.exists() and found.with_suffix(".html").exists():
            return str(found.with_suffix(".html"))
        return str(found)

    def end_headers(self) -> None:
        sent: dict[str, str] = {}
        path = self.path.split("?")[0]
        for pattern, headers in load_rules():
            hit = path.startswith(pattern[:-1]) if pattern.endswith("*") else path == pattern
            if hit:
                sent.update(headers)
        for key, value in sent.items():
            self.send_header(key, value)
        super().end_headers()

    def log_message(self, *args: object) -> None:
        pass


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8788
    Handler.extensions_map[".js"] = "text/javascript"
    print(f"http://localhost:{port}")
    handler = functools.partial(Handler, directory=str(SITE))
    ThreadingHTTPServer(("127.0.0.1", port), handler).serve_forever()
