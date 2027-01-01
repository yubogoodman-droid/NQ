import tempfile
import threading
import unittest
import zipfile
from datetime import date
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from downloader import (
    DownloadError,
    archive_needs_password,
    download,
    find_7z,
    looks_like_password_error,
    maybe_unlock_archive,
    probe,
    safe_filename,
    today_date_passwords,
    validate_url,
)

SAMPLE = "https://interactive-examples.mdn.mozilla.net/media/cc0-videos/flower.mp4"


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        return


class DownloaderTests(unittest.TestCase):
    def test_validate_url_rejects_non_http(self):
        with self.assertRaises(DownloadError):
            validate_url("file:///C:/secret.mp4")
        with self.assertRaises(DownloadError):
            validate_url("javascript:alert(1)")
        with self.assertRaises(DownloadError):
            validate_url("")

    def test_safe_filename_strips_windows_chars(self):
        self.assertEqual(safe_filename('a<b>:"c"/d|e?.mp4'), "a_b___c__d_e_.mp4")

    def test_today_date_passwords_use_only_today(self):
        values = today_date_passwords(date(2026, 12, 31))
        self.assertEqual(values[0], "20261231")
        self.assertIn("2026-12-31", values)
        self.assertTrue(all("2026" in value or value == "20261231" for value in values))
        self.assertNotIn("20261230", values)

    def test_password_error_detection(self):
        self.assertTrue(looks_like_password_error("Password protected video, use --video-password"))
        self.assertFalse(looks_like_password_error("HTTP Error 404: Not Found"))

    def test_probe_and_download_direct_mp4(self):
        info = probe(SAMPLE)
        self.assertEqual(info["source"], "direct")
        self.assertTrue(info["filename"].endswith(".mp4"))
        with tempfile.TemporaryDirectory() as tmp:
            path = download(SAMPLE, Path(tmp))
            self.assertTrue(path.exists())
            self.assertGreater(path.stat().st_size, 10_000)
            header = path.read_bytes()[:12]
            self.assertIn(b"ftyp", header)

    def _make_zip(self, folder: Path, name: str, password: str | None) -> Path:
        seven = find_7z()
        payload = folder / "clip.mp4"
        payload.write_bytes(b"fake-video-bytes-for-password-test")
        archive = folder / name
        if seven:
            import subprocess

            cmd = [seven, "a", "-tzip", "-y", str(archive), str(payload)]
            if password:
                cmd.insert(3, f"-p{password}")
                cmd.insert(4, "-mem=AES256")
            proc = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        else:
            with zipfile.ZipFile(archive, "w") as zf:
                zf.write(payload, arcname="clip.mp4")
            if password:
                self.skipTest("建立加密 zip 需要 7-Zip")
        payload.unlink()
        return archive

    def test_unlock_encrypted_zip_with_today_date(self):
        password = today_date_passwords()[0]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            archive = self._make_zip(folder, "locked.zip", password)
            self.assertTrue(archive_needs_password(archive))
            result = maybe_unlock_archive(archive, folder, None)
            self.assertEqual(result.name, "clip.mp4")
            self.assertEqual(result.read_bytes(), b"fake-video-bytes-for-password-test")

    def test_skip_unlock_when_zip_has_no_password(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            archive = self._make_zip(folder, "open.zip", None)
            self.assertFalse(archive_needs_password(archive))
            result = maybe_unlock_archive(archive, folder, None)
            self.assertEqual(result, archive)
            self.assertFalse((folder / "clip.mp4").exists())

    def test_skip_when_today_date_cannot_unlock(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            archive = self._make_zip(folder, "other.zip", "not-today")
            self.assertTrue(archive_needs_password(archive))
            result = maybe_unlock_archive(archive, folder, None)
            self.assertEqual(result, archive)
            self.assertFalse((folder / "clip.mp4").exists())

    def test_download_encrypted_zip_url(self):
        password = today_date_passwords()[0]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self._make_zip(folder, "locked.zip", password)
            handler = lambda *args, **kwargs: QuietHandler(*args, directory=str(folder), **kwargs)
            server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                port = server.server_address[1]
                out = folder / "out"
                path = download(f"http://127.0.0.1:{port}/locked.zip", out)
                self.assertEqual(path.name, "clip.mp4")
                self.assertTrue(path.exists())
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
