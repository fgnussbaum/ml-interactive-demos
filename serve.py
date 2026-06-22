"""Local dev server for site/."""
import re
import http.server
import functools

PORT = 8004
DIRECTORY = "site"

_IMMUTABLE = re.compile(r"plotly.*\.min\.js$")


class Handler(http.server.SimpleHTTPRequestHandler):
    # no store for instant updates for dev changes (avoids caching issues)
    def end_headers(self) -> None:
        if _IMMUTABLE.search(self.path):
            self.send_header("Cache-Control", "max-age=31536000, immutable")
        else:
            self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, format: str, *args: object) -> None:  # quieter output
        if self.command in ("GET", "HEAD") and str(args[1]) in ("200", "304"):
            return
        super().log_message(format, *args)


if __name__ == "__main__":
    handler = functools.partial(Handler, directory=DIRECTORY)
    with http.server.HTTPServer(("", PORT), handler) as httpd:
        print(f"Serving {DIRECTORY}/ at http://localhost:{PORT}")
        httpd.serve_forever()
