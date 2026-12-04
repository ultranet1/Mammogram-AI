"""Development stand-in for Triton."""

from __future__ import annotations

import argparse
import json
import logging
import struct
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch

# When executed as a script, Python already places this directory on sys.path.
# Avoid prepending the serving directory: its `triton/` model-repository folder
# would shadow NVIDIA's installed `triton` package during later imports.
try:  # package import in tests; direct import when launched as a script
    from ..contract import NETWORK, PNG_OUTPUTS, READER, UNKNOWN_VERSION, UNSUPPORTED
except ImportError:  # pragma: no cover - exercised by the container entrypoint
    from contract import NETWORK, PNG_OUTPUTS, READER, UNKNOWN_VERSION, UNSUPPORTED

from mammo_model.inference import finalize, prepare  # noqa: E402
from mammo_model.io import UnsupportedImageError  # noqa: E402

log = logging.getLogger("mammo.dev_server")
MAX_BODY = 128 * 1024 * 1024


class Repository:
    """Every resnet_cam2 version in the repository, loaded once (Triton's version_policy: all)."""

    def __init__(self, root: Path):
        self.root = root
        self.lock = threading.Lock()
        self.versions: dict[str, tuple[torch.jit.ScriptModule, dict]] = {}
        self.refresh()

    def refresh(self) -> None:
        with self.lock:
            for folder in sorted((self.root / NETWORK).glob("[0-9]*")):
                if folder.name not in self.versions and (folder / "model.pt").is_file():
                    card = json.loads((folder / "model_card.json").read_text())
                    self.versions[folder.name] = (torch.jit.load(str(folder / "model.pt")).eval(), card)
                    log.info("loaded %s version %s", NETWORK, folder.name)

    def get(self, version: str):
        if version not in self.versions:
            self.refresh()
        return self.versions.get(version)


def encode_bytes_tensor(values: list[bytes]) -> bytes:
    return b"".join(struct.pack("<I", len(v)) + v for v in values)


def decode_bytes_tensor(raw: bytes) -> list[bytes]:
    """Decode KServe BYTES tensors, rejecting truncated or trailing data."""
    out, i = [], 0
    while i < len(raw):
        if len(raw) - i < 4:
            raise ValueError("truncated BYTES tensor length prefix")
        (n,) = struct.unpack_from("<I", raw, i)
        i += 4
        end = i + n
        if end > len(raw):
            raise ValueError("truncated BYTES tensor value")
        out.append(raw[i:end])
        i = end
    return out


def read_mammogram(repo: Repository, image: bytes, version: str) -> dict:
    entry = repo.get(version)
    if entry is None:
        raise LookupError(f"{UNKNOWN_VERSION} {version}")
    network, card = entry
    prepared = prepare(image, card["image_size"], card["crop_pad_frac"])
    t0 = time.perf_counter()
    with torch.inference_mode():
        logits, cams = network(torch.from_numpy(prepared.tensor))
    prepared.timings_ms["inference"] = round((time.perf_counter() - t0) * 1000, 1)
    reading = finalize(logits.numpy(), cams.numpy(), prepared)
    outputs = {
        "SCORES": ("FP32", [2], np.array([reading.benign_score, reading.malignant_score], "<f4").tobytes()),
        "META": ("BYTES", [1], encode_bytes_tensor([json.dumps(reading.meta).encode()])),
    }
    for name, key in PNG_OUTPUTS.items():
        outputs[name] = ("BYTES", [1], encode_bytes_tensor([reading.pngs[key]]))
    return outputs


class Handler(BaseHTTPRequestHandler):
    repo: Repository
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # keep uploads' details out of logs
        log.debug("%s %s", self.command, self.path.split("?")[0])

    def _json(self, status: int, body: dict | None = None) -> None:
        payload = json.dumps(body or {}).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        parts = [p for p in self.path.split("?")[0].split("/") if p]
        if parts[:2] == ["v2", "health"]:
            return self._json(200 if self.repo.versions else 503)
        if parts[:2] == ["v2", "models"] and len(parts) >= 3:
            name = parts[2]
            if name == NETWORK and "versions" in parts:
                version = parts[parts.index("versions") + 1]
                return self._json(200 if self.repo.get(version) else 400)
            if parts[-1] == "ready":
                return self._json(200 if name in (READER, NETWORK) and self.repo.versions else 400)
            if name == READER:
                return self._json(200, {"name": READER, "platform": "python", "versions": ["1"]})
            if name == NETWORK:
                return self._json(200, {"name": NETWORK, "versions": sorted(self.repo.versions, key=int)})
        if parts == ["v2"]:
            return self._json(200, {"name": "mammo-dev-server", "extensions": ["binary_tensor_data"]})
        return self._json(404, {"error": "not found"})

    def do_POST(self):
        parts = [p for p in self.path.split("?")[0].split("/") if p]
        if not (parts[:3] == ["v2", "models", READER] and parts[-1] == "infer"):
            return self._json(404, {"error": f"only {READER} inference is served here"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            header_len = int(self.headers.get("Inference-Header-Content-Length", "0"))
        except ValueError:
            return self._json(400, {"error": "invalid request length header"})
        if length < 0 or header_len < 0 or header_len > length:
            return self._json(400, {"error": "invalid inference header length"})
        if length > MAX_BODY:
            return self._json(413, {"error": f"request larger than {MAX_BODY} bytes"})
        body = self.rfile.read(length)
        if len(body) != length:
            return self._json(400, {"error": "request body is truncated"})
        if header_len == 0:
            header_len = len(body)
        try:
            request = json.loads(body[:header_len])
            if not isinstance(request, dict) or not isinstance(request.get("inputs"), list):
                raise ValueError("request must contain an inputs array")
            binary, offset, tensors = body[header_len:], 0, {}
            for item in request["inputs"]:
                if not isinstance(item, dict) or not isinstance(item.get("name"), str):
                    raise ValueError("each input must have a name")
                size = item.get("parameters", {}).get("binary_data_size")
                if size is None:
                    data = item["data"]
                    if not isinstance(data, list):
                        raise ValueError(f"input {item['name']} data must be an array")
                    tensors[item["name"]] = [d.encode() if isinstance(d, str) else bytes(d) for d in data]
                else:
                    if not isinstance(size, int) or size < 0 or offset + size > len(binary):
                        raise ValueError(f"invalid binary_data_size for {item['name']}")
                    tensors[item["name"]] = decode_bytes_tensor(binary[offset:offset + size])
                    offset += size
            if offset != len(binary):
                raise ValueError("unexpected trailing binary tensor data")
            image, version = tensors["IMAGE"][0], tensors["MODEL_VERSION"][0].decode()
        except (KeyError, ValueError, IndexError, TypeError, UnicodeDecodeError, struct.error, json.JSONDecodeError) as exc:
            return self._json(400, {"error": f"malformed inference request: {exc}"})

        try:
            outputs = read_mammogram(self.repo, image, version)
        except UnsupportedImageError as exc:
            return self._json(400, {"error": f"{UNSUPPORTED} {exc}"})
        except LookupError as exc:
            return self._json(400, {"error": str(exc)})
        except Exception as exc:  # answer instead of dropping the connection
            log.exception("inference failed")
            return self._json(500, {"error": f"INTERNAL: {type(exc).__name__}: {exc}"})

        requested_outputs = request.get("outputs", [])
        if not isinstance(requested_outputs, list):
            return self._json(400, {"error": "outputs must be an array"})
        wanted = [o.get("name") for o in requested_outputs if isinstance(o, dict)] or list(outputs)
        unknown = sorted(set(wanted) - set(outputs))
        if unknown:
            return self._json(400, {"error": f"unknown requested outputs: {', '.join(unknown)}"})
        header = {"model_name": READER, "model_version": "1", "outputs": []}
        blobs = []
        for name in wanted:
            dtype, shape, raw = outputs[name]
            header["outputs"].append({"name": name, "datatype": dtype, "shape": shape,
                                      "parameters": {"binary_data_size": len(raw)}})
            blobs.append(raw)
        head = json.dumps(header).encode()
        payload = head + b"".join(blobs)
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Inference-Header-Content-Length", str(len(head)))
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def serve(repository: Path, host: str = "0.0.0.0", port: int = 8000) -> ThreadingHTTPServer:
    Handler.repo = Repository(repository)
    return ThreadingHTTPServer((host, port), Handler)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="mammo_reader dev server (KServe v2 HTTP)")
    ap.add_argument("--repository", default="/models")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    torch.set_num_threads(max(1, torch.get_num_threads()))
    server = serve(Path(args.repository), args.host, args.port)
    log.info("serving %s on %s:%d with versions %s", READER, args.host, args.port, sorted(Handler.repo.versions, key=int))
    server.serve_forever()
