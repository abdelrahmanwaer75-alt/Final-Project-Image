"""Small standard-library web server for the HTML inspection interface."""

from __future__ import annotations

import base64
import json
import os
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from python.src.pipeline import AVAILABLE_METHODS, process_image  # noqa: E402

MAX_UPLOAD_BYTES = 12 * 1024 * 1024
FRONTEND_DIR = PROJECT_ROOT / "frontend"
INDEX_PATH = FRONTEND_DIR / "index.html"
STATIC_FILES = {
    "/styles.css": (FRONTEND_DIR / "styles.css", "text/css; charset=utf-8"),
    "/app.js": (FRONTEND_DIR / "app.js", "text/javascript; charset=utf-8"),
}


def png_data_url(image: np.ndarray) -> str:
    """Encode a grayscale or RGB image as a PNG data URL."""
    value = np.asarray(image)
    if value.ndim == 3 and value.shape[2] == 3:
        value = cv2.cvtColor(value, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".png", value)
    if not ok:
        raise ValueError("Could not encode a result image")
    payload = base64.b64encode(encoded.tobytes()).decode("ascii")
    return f"data:image/png;base64,{payload}"


class InspectionHandler(BaseHTTPRequestHandler):
    """Serve the page and process in-memory image uploads."""

    server_version = "ConcreteCrackDemo/1.0"

    def do_GET(self):
        route = urlparse(self.path).path
        if route == "/healthz":
            self._send_json(200, {"status": "ok"})
            return
        if route in STATIC_FILES:
            asset_path, content_type = STATIC_FILES[route]
            self._send_bytes(200, asset_path.read_bytes(), content_type)
            return
        if route != "/":
            self.send_error(404)
            return
        page = INDEX_PATH.read_bytes()
        self._send_bytes(200, page, "text/html; charset=utf-8")

    def do_POST(self):
        route = urlparse(self.path)
        if route.path != "/api/process":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_UPLOAD_BYTES:
                self._send_json(413, {"error": "Choose an image under 12 MB."})
                return
            payload = self.rfile.read(length)
            encoded = np.frombuffer(payload, dtype=np.uint8)
            bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if bgr is None:
                self._send_json(400, {"error": "The uploaded file is not a readable image."})
                return
            image_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            query = parse_qs(route.query)
            method = query.get("method", ["Baseline 1"])[0]
            include_stages = query.get("include_stages", ["0"])[0] == "1"
            if method not in AVAILABLE_METHODS:
                self._send_json(400, {"error": "Unknown segmentation method."})
                return
            result = process_image(image_rgb, method)
            measurements = dict(result["measurements"])
            measurements["objects"] = sorted(
                measurements["objects"], key=lambda item: item["area"], reverse=True
            )[:50]
            response = {
                "method": method,
                "measurements": measurements,
                "processing_time_ms": result["processing_time_ms"],
                "original": png_data_url(image_rgb),
                "mask": png_data_url(result["mask"]),
                "overlay": png_data_url(result["overlay"]),
                "stage_count": len(result["stages"]),
            }
            if include_stages:
                response["stages"] = [
                    {
                        "name": stage["name"],
                        "time_ms": stage["time_ms"],
                        "image": png_data_url(stage["image"]),
                    }
                    for stage in result["stages"]
                ]
            self._send_json(200, response)
        except (ValueError, cv2.error) as error:
            self._send_json(400, {"error": str(error)})

    def _send_json(self, status: int, value: dict):
        body = json.dumps(value, separators=(",", ":")).encode("utf-8")
        self._send_bytes(status, body, "application/json; charset=utf-8")

    def _send_bytes(self, status: int, body: bytes, content_type: str):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data:; style-src 'self'; "
            "script-src 'self'; connect-src 'self'; base-uri 'self'; "
            "frame-ancestors 'none'",
        )
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format_string, *args):
        print("%s - %s" % (self.address_string(), format_string % args))


def main():
    """Run the demo server on the port supplied by the deployment host."""
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    server = ThreadingHTTPServer((host, port), InspectionHandler)
    url = f"http://{host}:{port}"
    print(f"Crack inspection demo running at {url}")
    if os.environ.get("OPEN_BROWSER") == "1":
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopping server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
