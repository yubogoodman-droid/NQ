#!/usr/bin/env python3
"""Local web UI: paste a URL and download the video."""

from __future__ import annotations

import json
import mimetypes
import posixpath
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from downloader import (
    DOWNLOAD_DIR,
    JOBS,
    DownloadError,
    format_bytes,
    format_duration,
    list_downloads,
    probe,
    start_job,
    validate_url,
)

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "static"
HOST = "127.0.0.1"
PORT = 8765


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(STATIC), **kwargs)

    def log_message(self, fmt: str, *args) -> None:
        print("[%s] %s" % (self.log_date_time_string(), fmt % args))

    def _json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > 20_000:
            raise DownloadError("請提供網址。")
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise DownloadError("請求格式錯誤。") from exc
        if not isinstance(data, dict):
            raise DownloadError("請求格式錯誤。")
        return data

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = unquote(parsed.path)

        if path == "/api/files":
            files = []
            for item in list_downloads():
                files.append({**item, "size_label": format_bytes(item["size"])})
            self._json({"files": files})
            return

        if path.startswith("/api/jobs/"):
            job_id = path.rsplit("/", 1)[-1]
            job = JOBS.get(job_id)
            if not job:
                self._json({"error": "找不到這個下載工作。"}, 404)
                return
            self._json(JOBS.as_dict(job))
            return

        if path.startswith("/files/"):
            name = posixpath.basename(path)
            target = (DOWNLOAD_DIR / name).resolve()
            if target.parent != DOWNLOAD_DIR.resolve() or not target.is_file():
                self.send_error(404, "File not found")
                return
            ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
            size = target.stat().st_size
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(size))
            self.send_header("Content-Disposition", f'attachment; filename="{target.name}"')
            self.end_headers()
            with open(target, "rb") as fh:
                while True:
                    chunk = fh.read(1024 * 256)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
            return

        if path in {"/", "/index.html"}:
            self.path = "/index.html"
        return super().do_GET()

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        try:
            data = self._read_json()
            url = validate_url(str(data.get("url") or ""))
            if parsed.path == "/api/info":
                info = probe(url)
                info["duration_label"] = format_duration(info.get("duration"))
                info["filesize_label"] = format_bytes(info.get("filesize"))
                self._json(info)
                return
            if parsed.path == "/api/download":
                job = start_job(url)
                self._json(JOBS.as_dict(job), 202)
                return
            self._json({"error": "未知的操作。"}, 404)
        except DownloadError as exc:
            self._json({"error": str(exc)}, 400)
        except Exception as exc:
            self._json({"error": f"伺服器錯誤：{exc}"}, 500)


def main() -> None:
    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"影片下載器已啟動：http://{HOST}:{PORT}")
    print("只下載你有權保存的影片。按 Ctrl+C 結束。")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")
        server.server_close()


if __name__ == "__main__":
    main()
