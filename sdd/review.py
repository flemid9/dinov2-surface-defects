import argparse
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
from urllib.parse import urlsplit

from .corrections import validate
from .data import catalog


def make_handler(queue_path, annotations, samples, port):
    queue = json.loads(queue_path.read_text(encoding="utf-8"))
    train = {s.key: s for s in samples if s.split == "train"}
    heldout = {s.sha256 for s in samples if s.split == "test"}
    files = {}
    allowed = {}
    for row in queue:
        sample = train.get(row["image"])
        if sample is None or sample.sha256 != row["sha256"] or sample.sha256 in heldout:
            raise ValueError(f"Stale or non-training review item: {row['image']}")
        allowed[sample.key] = sample
        overlay = row["overlay"]
        if Path(overlay).name != overlay or not overlay.endswith(".png"):
            raise ValueError(f"Invalid overlay filename: {overlay}")
        files[f"/overlay/{overlay}"] = queue_path.parent / overlay
        files[f"/image/{sample.key}"] = sample.image

    class Handler(BaseHTTPRequestHandler):
        def send_bytes(self, status, content_type, body):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, status, value):
            self.send_bytes(status, "application/json", json.dumps(value).encode("utf-8"))

        def allowed_host(self):
            return self.headers.get("Host") in (f"localhost:{port}", f"127.0.0.1:{port}")

        def do_GET(self):
            if not self.allowed_host():
                self.send_error(403)
                return
            route = urlsplit(self.path).path
            if route == "/":
                self.send_bytes(200, "text/html; charset=utf-8", Path(__file__).with_name("review.html").read_bytes())
            elif route == "/queue":
                self.send_json(200, queue)
            elif route in files:
                try:
                    image = files[route].read_bytes()
                except FileNotFoundError:
                    self.send_error(404, "Review image is missing")
                else:
                    self.send_bytes(200, "image/png", image)
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/annotations":
                self.send_error(404)
                return
            if not self.allowed_host() or self.headers.get("X-Local-Review") != "1":
                self.send_error(403)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 16384:
                    raise ValueError("Annotation request must be at most 16 KB")
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict) or not isinstance(body.get("image"), str):
                    raise ValueError("Expected an annotation object with an image key")
                sample = allowed.get(body["image"])
                if sample is None:
                    raise ValueError("Image is not in this training error queue")
                row = {key: body[key] for key in ("image", "sha256", "annotator", "note", "label", "box") if key in body}
                row["timestamp"] = datetime.now(timezone.utc).isoformat()
                validate(row, sample)
            except ValueError as error:
                self.send_json(400, {"error": str(error)})
                return
            try:
                annotations.parent.mkdir(parents=True, exist_ok=True)
                with annotations.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            except OSError as error:
                self.log_error("Cannot append annotation: %s", error)
                self.send_json(500, {"error": "Could not write annotation; see server log"})
                return
            self.send_json(201, {"saved": True})

    return Handler


def main():
    parser = argparse.ArgumentParser(description="Review out-of-fold training errors on loopback.")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--run", type=Path, default=Path("runs/baseline"))
    parser.add_argument("--annotations", type=Path, default=Path("runs/annotations.jsonl"))
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    samples, problems, _ = catalog(args.data)
    if problems:
        raise ValueError(f"Dataset audit problems: {problems}")
    handler = make_handler(args.run / "review" / "queue.json", args.annotations, samples, args.port)
    with HTTPServer(("127.0.0.1", args.port), handler) as server:
        print(f"Review at http://127.0.0.1:{args.port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
