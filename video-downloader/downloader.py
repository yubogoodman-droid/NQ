"""Download videos from a URL the user provides.

Supports direct media files, HLS playlists, and sites handled by yt-dlp.
Only download content you own or have permission to save.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable
from urllib.parse import unquote, urlparse

import requests
import yt_dlp

ROOT = Path(__file__).resolve().parent
DOWNLOAD_DIR = ROOT / "downloads"
DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)

DIRECT_EXTS = {
    ".mp4",
    ".webm",
    ".mkv",
    ".mov",
    ".m4v",
    ".avi",
    ".flv",
    ".wmv",
    ".mpg",
    ".mpeg",
    ".ts",
    ".m3u8",
    ".mpd",
}

MEDIA_TYPES = (
    "video/",
    "audio/",
    "application/vnd.apple.mpegurl",
    "application/x-mpegurl",
    "application/dash+xml",
    "application/octet-stream",
)

ProgressFn = Callable[[dict], None]


class DownloadError(Exception):
    """Raised when a URL cannot be downloaded."""


def validate_url(raw: str) -> str:
    url = (raw or "").strip()
    if not url:
        raise DownloadError("請貼上影片網址。")
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise DownloadError("網址必須是 http 或 https。")
    return url


def safe_filename(name: str, default: str = "video") -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .")
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned:
        cleaned = default
    return cleaned[:120]


def unique_path(directory: Path, filename: str) -> Path:
    path = directory / filename
    if not path.exists():
        return path
    stem = path.stem
    suffix = path.suffix
    for i in range(2, 1000):
        candidate = directory / f"{stem} ({i}){suffix}"
        if not candidate.exists():
            return candidate
    return directory / f"{stem}-{uuid.uuid4().hex[:8]}{suffix}"


def _session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT, "Accept": "*/*"})
    return session


def _looks_direct(url: str) -> bool:
    path = unquote(urlparse(url).path).lower()
    return any(path.endswith(ext) for ext in DIRECT_EXTS)


def _filename_from_url(url: str, content_type: str | None = None) -> str:
    path = unquote(urlparse(url).path)
    name = Path(path).name
    if name and "." in name:
        return safe_filename(name)
    ext = ".mp4"
    if content_type:
        mapping = {
            "video/webm": ".webm",
            "video/quicktime": ".mov",
            "video/x-matroska": ".mkv",
            "application/vnd.apple.mpegurl": ".mp4",
            "application/x-mpegurl": ".mp4",
        }
        ext = mapping.get(content_type.split(";")[0].strip().lower(), ".mp4")
    return f"video{ext}"


def probe_direct(url: str) -> dict | None:
    """Return metadata if the URL looks like a direct media file."""
    session = _session()
    headers = {}
    content_type = ""
    size = None
    try:
        head = session.head(url, allow_redirects=True, timeout=20)
        if head.ok:
            headers = head.headers
            content_type = (head.headers.get("Content-Type") or "").lower()
            length = head.headers.get("Content-Length")
            size = int(length) if length and length.isdigit() else None
            url = head.url
    except requests.RequestException:
        headers = {}

    is_media = any(content_type.startswith(prefix) for prefix in MEDIA_TYPES)
    if not is_media and not _looks_direct(url):
        return None

    filename = _filename_from_url(url, content_type)
    title = Path(filename).stem
    return {
        "url": url,
        "title": title,
        "filename": filename,
        "ext": Path(filename).suffix.lstrip(".") or "mp4",
        "duration": None,
        "thumbnail": None,
        "filesize": size,
        "source": "direct",
        "content_type": content_type,
    }


def probe_ytdlp(url: str) -> dict:
    opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "noplaylist": True,
        "socket_timeout": 30,
    }
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False)
    except Exception as exc:  # yt-dlp raises many extractor errors
        raise DownloadError(f"無法解析這個網址：{exc}") from exc

    if not info:
        raise DownloadError("找不到可下載的影片。")
    if info.get("_type") == "playlist":
        entries = [e for e in (info.get("entries") or []) if e]
        if not entries:
            raise DownloadError("這個播放清單是空的。")
        info = entries[0]

    title = info.get("title") or "video"
    ext = info.get("ext") or "mp4"
    return {
        "url": url,
        "title": title,
        "filename": f"{safe_filename(title)}.{ext}",
        "ext": ext,
        "duration": info.get("duration"),
        "thumbnail": info.get("thumbnail"),
        "filesize": info.get("filesize") or info.get("filesize_approx"),
        "source": "yt-dlp",
        "uploader": info.get("uploader") or info.get("channel"),
        "webpage_url": info.get("webpage_url") or url,
    }


def probe(url: str) -> dict:
    url = validate_url(url)
    direct = probe_direct(url)
    if direct and (_looks_direct(url) or (direct.get("content_type") or "").startswith(("video/", "audio/"))):
        return direct
    try:
        return probe_ytdlp(url)
    except DownloadError:
        if direct:
            return direct
        raise


def _download_direct(url: str, dest: Path, progress: ProgressFn | None) -> Path:
    session = _session()
    with session.get(url, stream=True, timeout=60, allow_redirects=True) as resp:
        resp.raise_for_status()
        total = resp.headers.get("Content-Length")
        total_n = int(total) if total and total.isdigit() else None
        downloaded = 0
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if not chunk:
                    continue
                fh.write(chunk)
                downloaded += len(chunk)
                if progress:
                    percent = (downloaded / total_n * 100) if total_n else None
                    progress(
                        {
                            "status": "downloading",
                            "downloaded": downloaded,
                            "total": total_n,
                            "percent": percent,
                            "speed": None,
                        }
                    )
        tmp.replace(dest)
    if progress:
        progress({"status": "finished", "percent": 100, "filename": str(dest)})
    return dest


def _download_hls(url: str, dest: Path, progress: ProgressFn | None) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise DownloadError("這是串流影片，需要 ffmpeg 才能合併下載。")
    if progress:
        progress({"status": "downloading", "percent": None, "message": "正在用 ffmpeg 下載串流…"})
    cmd = [
        ffmpeg,
        "-y",
        "-user_agent",
        USER_AGENT,
        "-i",
        url,
        "-c",
        "copy",
        "-bsf:a",
        "aac_adtstoasc",
        str(dest),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not dest.exists() or dest.stat().st_size == 0:
        err = (proc.stderr or proc.stdout or "ffmpeg 失敗").strip().splitlines()
        raise DownloadError(err[-1] if err else "ffmpeg 下載失敗")
    if progress:
        progress({"status": "finished", "percent": 100, "filename": str(dest)})
    return dest


def _download_ytdlp(url: str, dest_dir: Path, progress: ProgressFn | None) -> Path:
    last_file: dict[str, str] = {}

    def hook(data: dict) -> None:
        status = data.get("status")
        if status == "downloading" and progress:
            total = data.get("total_bytes") or data.get("total_bytes_estimate")
            downloaded = data.get("downloaded_bytes") or 0
            percent = (downloaded / total * 100) if total else None
            progress(
                {
                    "status": "downloading",
                    "downloaded": downloaded,
                    "total": total,
                    "percent": percent,
                    "speed": data.get("speed"),
                    "eta": data.get("eta"),
                }
            )
        elif status == "finished":
            last_file["path"] = data.get("filename") or ""
            if progress:
                progress({"status": "merging", "percent": 99, "message": "正在合併影音…"})

    outtmpl = str(dest_dir / "%(title).120B.%(ext)s")
    opts = {
        "outtmpl": outtmpl,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "progress_hooks": [hook],
        "merge_output_format": "mp4",
        "format": "bv*+ba/b",
        "windowsfilenames": True,
        "retries": 3,
        "fragment_retries": 3,
        "socket_timeout": 30,
    }
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True)
            if info and info.get("_type") == "playlist":
                entries = [e for e in (info.get("entries") or []) if e]
                info = entries[0] if entries else info
            prepared = ydl.prepare_filename(info) if info else last_file.get("path")
    except Exception as exc:
        raise DownloadError(f"下載失敗：{exc}") from exc

    candidates = []
    if prepared:
        base = Path(prepared)
        candidates.extend([base, base.with_suffix(".mp4"), base.with_suffix(".mkv"), base.with_suffix(".webm")])
    if last_file.get("path"):
        p = Path(last_file["path"])
        candidates.extend([p, p.with_suffix(".mp4")])

    for path in candidates:
        if path.exists() and path.stat().st_size > 0:
            if progress:
                progress({"status": "finished", "percent": 100, "filename": str(path)})
            return path

    newest = max(dest_dir.glob("*"), key=lambda p: p.stat().st_mtime, default=None)
    if newest and newest.is_file() and newest.suffix not in {".part", ".ytdl"}:
        if progress:
            progress({"status": "finished", "percent": 100, "filename": str(newest)})
        return newest
    raise DownloadError("下載完成，但找不到輸出檔。")


def download(url: str, dest_dir: Path | None = None, progress: ProgressFn | None = None) -> Path:
    url = validate_url(url)
    dest_dir = Path(dest_dir) if dest_dir else DOWNLOAD_DIR
    dest_dir.mkdir(parents=True, exist_ok=True)

    info = probe(url)
    source = info.get("source")
    filename = safe_filename(info.get("filename") or "video.mp4")
    dest = unique_path(dest_dir, filename)

    path_ext = Path(unquote(urlparse(url).path)).suffix.lower()
    content_type = (info.get("content_type") or "").lower()

    if path_ext in {".m3u8", ".mpd"} or "mpegurl" in content_type or "dash+xml" in content_type:
        if dest.suffix.lower() != ".mp4":
            dest = unique_path(dest_dir, dest.stem + ".mp4")
        return _download_hls(url, dest, progress)

    if source == "direct":
        return _download_direct(info.get("url") or url, dest, progress)

    return _download_ytdlp(url, dest_dir, progress)


@dataclass
class Job:
    id: str
    url: str
    status: str = "queued"
    percent: float | None = 0
    message: str = "排隊中"
    filename: str | None = None
    error: str | None = None
    title: str | None = None
    created: float = field(default_factory=time.time)


class JobStore:
    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def create(self, url: str) -> Job:
        job = Job(id=uuid.uuid4().hex[:12], url=url)
        with self._lock:
            self._jobs[job.id] = job
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def update(self, job_id: str, **kwargs) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            for key, value in kwargs.items():
                setattr(job, key, value)

    def as_dict(self, job: Job) -> dict:
        return {
            "id": job.id,
            "url": job.url,
            "status": job.status,
            "percent": job.percent,
            "message": job.message,
            "filename": job.filename,
            "error": job.error,
            "title": job.title,
        }


JOBS = JobStore()


def start_job(url: str) -> Job:
    url = validate_url(url)
    job = JOBS.create(url)

    def run() -> None:
        JOBS.update(job.id, status="running", message="正在分析網址…", percent=1)

        def on_progress(data: dict) -> None:
            status = data.get("status")
            percent = data.get("percent")
            if status == "merging":
                JOBS.update(job.id, status="running", message="正在合併影音…", percent=99)
            elif status == "finished":
                JOBS.update(job.id, percent=100, message="下載完成")
            else:
                msg = data.get("message") or "下載中…"
                if percent is not None:
                    msg = f"下載中 {percent:.1f}%"
                JOBS.update(job.id, status="running", message=msg, percent=percent)

        try:
            info = probe(url)
            JOBS.update(job.id, title=info.get("title"), message="開始下載…")
            path = download(url, DOWNLOAD_DIR, on_progress)
            JOBS.update(
                job.id,
                status="done",
                percent=100,
                message="下載完成",
                filename=path.name,
                title=info.get("title") or path.stem,
            )
        except Exception as exc:
            JOBS.update(job.id, status="error", message="下載失敗", error=str(exc), percent=None)

    threading.Thread(target=run, daemon=True).start()
    return job


def list_downloads() -> list[dict]:
    files = []
    for path in sorted(DOWNLOAD_DIR.glob("*"), key=lambda p: p.stat().st_mtime, reverse=True):
        if not path.is_file() or path.suffix in {".part", ".ytdl"}:
            continue
        files.append(
            {
                "name": path.name,
                "size": path.stat().st_size,
                "mtime": path.stat().st_mtime,
            }
        )
    return files


def format_bytes(n: int | None) -> str:
    if not n:
        return "未知大小"
    units = ["B", "KB", "MB", "GB"]
    size = float(n)
    for unit in units:
        if size < 1024 or unit == units[-1]:
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return f"{n} B"


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "未知長度"
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"
