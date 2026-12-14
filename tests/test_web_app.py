"""HTTP integration test for the HTML demo backend."""

import json
import threading
import unittest
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np

from python.app.server import InspectionHandler, get_frozen_method
from python.src.pipeline import process_image


class WebDemoTests(unittest.TestCase):
    def test_page_and_processing_endpoint(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), InspectionHandler)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        base = f"http://127.0.0.1:{server.server_port}"
        try:
            with urlopen(base + "/healthz", timeout=5) as response:
                self.assertEqual(json.loads(response.read())["status"], "ok")
            with urlopen(base + "/api/info", timeout=5) as response:
                self.assertIn("frozen_method", json.loads(response.read()))
                self.assertIn(
                    "img-src 'self' data: blob:",
                    response.headers["Content-Security-Policy"],
                )
            with urlopen(base + "/", timeout=5) as response:
                page = response.read().decode("utf-8")
                self.assertIn('id="run-button"', page)
                self.assertIn('id="image-input"', page)
                self.assertNotIn('id="single-input"', page)
                self.assertIn('id="dataset-mode"', page)
                self.assertIn('id="dataset-run-button"', page)
                self.assertIn('id="dataset-results"', page)
                self.assertIn('data-dataset-picker="images:single"', page)
                self.assertIn('data-dataset-picker="masks:folder"', page)
                self.assertIn("multiple", page)
                self.assertIn("/styles.css", page)
                self.assertIn("/app.js", page)
            with self.assertRaises(HTTPError) as missing_asset:
                urlopen(base + "/missing.css", timeout=5)
            self.assertEqual(missing_asset.exception.code, 404)
            missing_asset.exception.close()
            with urlopen(base + "/styles.css", timeout=5) as response:
                self.assertIn("text/css", response.headers["Content-Type"])
                self.assertIn(b"@media", response.read())
            with urlopen(base + "/app.js", timeout=5) as response:
                self.assertIn("javascript", response.headers["Content-Type"])
                app_script = response.read()
                self.assertIn(b"Processing stages", app_script)
                self.assertIn(b"webkitdirectory", app_script)
            source = np.arange(48 * 48, dtype=np.uint32).reshape(48, 48) % 256
            image = np.dstack([source.astype(np.uint8)] * 3)
            ok, encoded = cv2.imencode(".png", image)
            self.assertTrue(ok)
            request = Request(
                base + "/api/process?method=Baseline%201",
                data=encoded.tobytes(),
                headers={"Content-Type": "image/png"},
                method="POST",
            )
            with urlopen(request, timeout=10) as response:
                result = json.loads(response.read())
            self.assertEqual(result["method"], "Baseline 1")
            self.assertTrue(result["mask"].startswith("data:image/png;base64,"))
            self.assertGreater(result["stage_count"], 0)
            self.assertNotIn("stages", result)
            self.assertIn("object_count", result["measurements"])
            self.assertIn("objects", result["measurements"])
            stage_request = Request(
                base + "/api/process?method=Baseline%201&include_stages=1",
                data=encoded.tobytes(),
                headers={"Content-Type": "image/png"},
                method="POST",
            )
            with urlopen(stage_request, timeout=10) as response:
                stage_result = json.loads(response.read())
            self.assertEqual(len(stage_result["stages"]), result["stage_count"])

            flat_image = np.zeros((16, 16, 3), dtype=np.uint8)
            predicted_mask = process_image(
                cv2.cvtColor(flat_image, cv2.COLOR_BGR2RGB), get_frozen_method()
            )["mask"]
            reference_mask = np.where(predicted_mask > 0, 255, 0).astype(np.uint8)
            image_ok, image_encoded = cv2.imencode(".png", flat_image)
            mask_ok, mask_encoded = cv2.imencode(".png", reference_mask)
            self.assertTrue(image_ok and mask_ok)
            boundary = "----cse281datasetboundary"
            parts = []
            for field, filename, content in [
                ("image", "sample.png", image_encoded.tobytes()),
                ("mask", "sample_mask.png", mask_encoded.tobytes()),
            ]:
                parts.extend([
                    f"--{boundary}\r\n".encode(),
                    (
                        f'Content-Disposition: form-data; name="{field}"; '
                        f'filename="{filename}"\r\n'
                    ).encode(),
                    b"Content-Type: image/png\r\n\r\n",
                    content,
                    b"\r\n",
                ])
            parts.append(f"--{boundary}--\r\n".encode())
            dataset_request = Request(
                base + "/api/evaluate?include_preview=1",
                data=b"".join(parts),
                headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
                method="POST",
            )
            with urlopen(dataset_request, timeout=10) as response:
                evaluation = json.loads(response.read())
            self.assertEqual(evaluation["iou"], 1.0)
            self.assertTrue(evaluation["rle"]["lossless"])
            self.assertGreater(evaluation["rle"]["compression_ratio"], 0)
            self.assertGreaterEqual(evaluation["rle"]["encode_decode_ms"], 0)
            self.assertTrue(evaluation["mask_preview"].startswith("data:image/png;base64,"))
        finally:
            server.shutdown()
            server.server_close()
            worker.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
