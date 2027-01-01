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
import zipfile
from dataclasses import dataclass, field
from datetime import date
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

ARCHIVE_EXTS = {".zip", ".7z", ".rar"}

VIDEO_EXTS = {".mp4", ".webm", ".mkv", ".mov", ".m4v", ".avi", ".flv", ".wmv", ".mpg", ".mpeg", ".ts"}

MEDIA_TYPES = (
    "video/",
    "audio/",
    "application/vnd.apple.mpegurl",
    "application/x-mpegurl",
    "application/dash+xml",
    "application/zip",
    "application/x-zip-compressed",
    "application/x-7z-compressed",
    "application/vnd.rar",
    "application/x-rar-compressed",
    "application/octet-stream",
)

PASSWORD_HINTS = (
    "password",
    "passwd",
    "密碼",
    "encrypted",
    "wrong password",
    "video password",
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


def today_date_passwords(today: date | None = None) -> list[str]:
    """Common writings of today's date. No other dates or wordlists."""
    day = today or date.today()
    values = [
        day.strftime("%Y%m%d"),
        day.strftime("%Y-%m-%d"),
        day.strftime("%Y/%m/%d"),
        day.strftime("%Y.%m.%d"),
    ]
    seen: list[str] = []
    for value in values:
        if value not in seen:
            seen.append(value)
    return seen


def looks_like_password_error(exc: BaseException | str) -> bool:
    text = str(exc).lower()
    return any(hint in text for hint in PASSWORD_HINTS)


def find_7z() -> str | None:
    found = shutil.which("7z") or shutil.which("7z.exe")
    if found:
        return found
    for candidate in (
        Path(r"C:\Program Files\7-Zip\7z.exe"),
        Path(r"C:\Program Files (x86)\7-Zip\7z.exe"),
    ):
        if candidate.exists():
            return str(candidate)
    return None


def _looks_direct(url: str) -> bool:
    path = unquote(urlparse(url).path).lower()
    return any(path.endswith(ext) for ext in DIRECT_EXTS | ARCHIVE_EXTS)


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


def _ytdlp_extract(
    url: str,
    download_file: bool,
    password: str | None,
    hook=None,
    outtmpl: str | None = None,
):
    opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": not download_file,
        "noplaylist": True,
        "socket_timeout": 30,
    }
    if password:
        opts["videopassword"] = password
    if hook:
        opts["progress_hooks"] = [hook]
    if download_file:
        opts.update(
            {
                "outtmpl": outtmpl,
                "merge_output_format": "mp4",
                "format": "bv*+ba/b",
                "windowsfilenames": True,
                "retries": 3,
                "fragment_retries": 3,
            }
        )
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=download_file)
        prepared = ydl.prepare_filename(info) if info and download_file else None
    return info, prepared


def _with_date_password(action):
    """Try without a password first. If a password is required, use today's date."""
    try:
        return action(None)
    except Exception as exc:
        if not looks_like_password_error(exc):
            raise
        last_error: Exception = exc
        for password in today_date_passwords():
            try:
                return action(password)
            except Exception as retry_exc:
                last_error = retry_exc
        raise DownloadError("這個內容有密碼，今天日期解不開，已略過。") from last_error


def probe_ytdlp(url: str) -> dict:
    def action(password: str | None):
        return _ytdlp_extract(url, download_file=False, password=password)

    try:
        info, _prepared = _with_date_password(action)
    except DownloadError:
        raise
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
    content_type = (direct.get("content_type") or "") if direct else ""
    if direct and (
        _looks_direct(url)
        or content_type.startswith(("video/", "audio/"))
        or any(token in content_type for token in ("zip", "7z", "rar"))
    ):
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

    def action(password: str | None):
        return _ytdlp_extract(
            url,
            download_file=True,
            password=password,
            hook=hook,
            outtmpl=outtmpl,
        )

    try:
        info, prepared = _with_date_password(action)
        if info and info.get("_type") == "playlist":
            entries = [e for e in (info.get("entries") or []) if e]
            info = entries[0] if entries else info
        if not prepared and info:
            prepared = last_file.get("path")
    except DownloadError:
        raise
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
        path = _download_direct(info.get("url") or url, dest, progress)
    else:
        path = _download_ytdlp(url, dest_dir, progress)
    return maybe_unlock_archive(path, dest_dir, progress)


def _run_7z(args: list[str]) -> subprocess.CompletedProcess[str]:
    seven = find_7z()
    if not seven:
        raise DownloadError("需要 7-Zip 才能解開壓縮檔。")
    return subprocess.run(
        [seven, *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def archive_needs_password(path: Path) -> bool:
    if path.suffix.lower() not in ARCHIVE_EXTS:
        return False
    seven = find_7z()
    if seven:
        proc = _run_7z(["t", "-y", str(path)])
        if proc.returncode == 0:
            return False
        text = f"{proc.stdout}\n{proc.stderr}"
        return looks_like_password_error(text)
    if path.suffix.lower() == ".zip" and zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as zf:
            return any(info.flag_bits & 0x1 for info in zf.infolist())
    return False


def _extract_with_7z(path: Path, dest_dir: Path, password: str) -> list[Path]:
    before = {p.resolve() for p in dest_dir.iterdir() if p.is_file()}
    proc = _run_7z(["e", "-y", "-aou", f"-p{password}", f"-o{dest_dir}", str(path)])
    after = [p for p in dest_dir.iterdir() if p.is_file() and p.resolve() not in before]
    if proc.returncode != 0 or not after or any(p.stat().st_size == 0 for p in after):
        for leftover in after:
            leftover.unlink(missing_ok=True)
        text = f"{proc.stdout}\n{proc.stderr}"
        raise DownloadError(text.strip().splitlines()[-1] if text.strip() else "解壓縮失敗")
    return after


def _extract_zip_with_password(path: Path, dest_dir: Path, password: str) -> list[Path]:
    extracted: list[Path] = []
    with zipfile.ZipFile(path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = safe_filename(Path(info.filename).name)
            target = unique_path(dest_dir, name)
            with zf.open(info, pwd=password.encode("utf-8")) as src, open(target, "wb") as out:
                shutil.copyfileobj(src, out)
            extracted.append(target)
    return extracted


def maybe_unlock_archive(path: Path, dest_dir: Path, progress: ProgressFn | None) -> Path:
    if path.suffix.lower() not in ARCHIVE_EXTS:
        return path
    if not archive_needs_password(path):
        return path

    if progress:
        progress({"status": "downloading", "percent": None, "message": "檔案有密碼，正在用今天日期解開…"})

    extracted: list[Path] = []
    for password in today_date_passwords():
        try:
            if find_7z():
                extracted = _extract_with_7z(path, dest_dir, password)
            elif path.suffix.lower() == ".zip":
                extracted = _extract_zip_with_password(path, dest_dir, password)
            else:
                return path
            if extracted:
                break
        except Exception:
            extracted = []

    if not extracted:
        if progress:
            progress({"status": "finished", "percent": 100, "message": "有密碼，但今天日期解不開，已略過"})
        return path

    videos = [p for p in extracted if p.suffix.lower() in VIDEO_EXTS]
    result = videos[0] if len(videos) == 1 else extracted[0]
    if progress:
        progress({"status": "finished", "percent": 100, "filename": str(result), "message": "已用今天日期解開密碼"})
    return result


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
            note = {"message": "下載完成"}

            def on_progress_with_note(data: dict) -> None:
                on_progress(data)
                if data.get("message"):
                    note["message"] = data["message"]

            path = download(url, DOWNLOAD_DIR, on_progress_with_note)
            done_message = note["message"] if "密碼" in note["message"] or "解開" in note["message"] else "下載完成"
            JOBS.update(
                job.id,
                status="done",
                percent=100,
                message=done_message,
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
