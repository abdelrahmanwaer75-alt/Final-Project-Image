"""Small standard-library web server for the HTML inspection interface."""

from __future__ import annotations

import base64
import json
import os
import sys
import time
import webbrowser
from email.parser import BytesParser
from email.policy import default
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from python.src.pipeline import AVAILABLE_METHODS, process_image  # noqa: E402
from python.src.compression import rle_decode, rle_encode  # noqa: E402
from python.src.metrics import calculate_iou, calculate_metrics  # noqa: E402

MAX_UPLOAD_BYTES = 12 * 1024 * 1024
MAX_EVALUATION_BYTES = 2 * MAX_UPLOAD_BYTES + 1024 * 1024
FRONTEND_DIR = PROJECT_ROOT / "frontend"
INDEX_PATH = FRONTEND_DIR / "index.html"
STATIC_FILES = {
    "/styles.css": (FRONTEND_DIR / "styles.css", "text/css; charset=utf-8"),
    "/app.js": (FRONTEND_DIR / "app.js", "text/javascript; charset=utf-8"),
}


def parse_multipart(content_type: str, payload: bytes) -> dict[str, tuple[str, bytes]]:
    """Read named file fields from a browser multipart/form-data request."""
    envelope = (
        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n"
    ).encode("ascii", errors="strict") + payload
    message = BytesParser(policy=default).parsebytes(envelope)
    if not message.is_multipart():
        raise ValueError("Send an image file and its matching mask folder.")
    fields = {}
    for part in message.iter_parts():
        if part.get_content_disposition() != "form-data":
            continue
        name = part.get_param("name", header="content-disposition")
        filename = part.get_filename()
        if name and filename:
            fields[name] = (Path(filename).name, part.get_payload(decode=True) or b"")
    return fields


def get_frozen_method() -> str:
    """Return the method selected on the primary development split."""
    config_path = PROJECT_ROOT / "configs" / "final.json"
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        method = config.get("selected_method", "Baseline 1")
    except (OSError, json.JSONDecodeError):
        method = "Baseline 1"
    return method if method in AVAILABLE_METHODS else "Baseline 1"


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
        if route == "/api/info":
            self._send_json(200, {"frozen_method": get_frozen_method()})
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
        if route.path == "/api/evaluate":
            self._evaluate_dataset_pair(route)
            return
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

    def _evaluate_dataset_pair(self, route):
        """Evaluate one uploaded image/mask pair using the frozen final method."""
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_EVALUATION_BYTES:
                self._send_json(
                    413,
                    {"error": "Each image and mask must be no larger than 12 MB."},
                )
                return
            fields = parse_multipart(
                self.headers.get("Content-Type", ""), self.rfile.read(length)
            )
            if "image" not in fields or "mask" not in fields:
                raise ValueError("Choose both an image file and its matching mask.")
            image_name, image_payload = fields["image"]
            mask_name, mask_payload = fields["mask"]
            if len(image_payload) > MAX_UPLOAD_BYTES or len(mask_payload) > MAX_UPLOAD_BYTES:
                self._send_json(
                    413,
                    {"error": "Each image and mask must be no larger than 12 MB."},
                )
                return

            image_bgr = cv2.imdecode(
                np.frombuffer(image_payload, dtype=np.uint8), cv2.IMREAD_COLOR
            )
            ground_truth_gray = cv2.imdecode(
                np.frombuffer(mask_payload, dtype=np.uint8), cv2.IMREAD_GRAYSCALE
            )
            if image_bgr is None or ground_truth_gray is None:
                raise ValueError("The image or mask file is not a readable image.")
            if image_bgr.shape[:2] != ground_truth_gray.shape:
                raise ValueError(
                    f"Image/mask dimensions differ for {image_name} and {mask_name}."
                )

            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            ground_truth = ground_truth_gray > 127
            method = get_frozen_method()
            result = process_image(image_rgb, method)
            prediction = result["mask"] > 0
            precision, recall, f1 = calculate_metrics(ground_truth, prediction)

            rle_start = time.perf_counter()
            encoded = rle_encode(prediction)
            decoded = rle_decode(encoded)
            rle_time_ms = (time.perf_counter() - rle_start) * 1000
            lossless = bool(np.array_equal(decoded.astype(bool), prediction))
            response = {
                "image_name": image_name,
                "mask_name": mask_name,
                "method": method,
                "iou": calculate_iou(prediction, ground_truth),
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "processing_time_ms": result["processing_time_ms"],
                "rle": {
                    "raw_bytes": int(prediction.size),
                    "compressed_bytes": len(encoded),
                    "compression_ratio": float(prediction.size / len(encoded)),
                    "lossless": lossless,
                    "encode_decode_ms": rle_time_ms,
                },
            }
            query = parse_qs(route.query)
            if query.get("include_preview", ["0"])[0] == "1":
                response["mask_preview"] = png_data_url(result["mask"])
                response["overlay_preview"] = png_data_url(result["overlay"])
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
            "default-src 'self'; img-src 'self' data: blob:; style-src 'self'; "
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
