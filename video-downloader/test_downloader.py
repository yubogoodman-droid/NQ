import tempfile
import unittest
from pathlib import Path

from downloader import DownloadError, download, probe, safe_filename, validate_url

SAMPLE = "https://interactive-examples.mdn.mozilla.net/media/cc0-videos/flower.mp4"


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


if __name__ == "__main__":
    unittest.main()
