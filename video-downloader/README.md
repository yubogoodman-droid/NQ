# 影片下載器

給一個影片網址，下載到本機 `downloads` 資料夾。

若下載內容或影片頁有密碼，程式會用當天日期（例如 `20261231`、`2026-12-31`）嘗試解開。沒有密碼就直接下載。今天日期解不開時會略過，並保留已下載的檔案。

請只下載你擁有、或已獲授權保存的內容。部分網站禁止下載，請遵守該網站條款。

## 安裝

```bash
python -m pip install -r requirements.txt
```

需要 [ffmpeg](https://ffmpeg.org/) 才能合併部分影音，以及下載 m3u8 串流。解開有密碼的壓縮檔需要 [7-Zip](https://www.7-zip.org/)。

## 網頁介面

```bash
python app.py
```

瀏覽器打開 http://127.0.0.1:8765 ，貼上網址後按「查看資訊」或「下載」。

## 命令列

```bash
python download.py "https://example.com/video.mp4"
python download.py --info "https://example.com/watch?v=xxxx"
```

檔案會存到 `downloads/`。
