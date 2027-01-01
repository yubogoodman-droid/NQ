const urlInput = document.getElementById("url");
const infoBtn = document.getElementById("infoBtn");
const downloadBtn = document.getElementById("downloadBtn");
const refreshBtn = document.getElementById("refreshBtn");
const errorEl = document.getElementById("error");
const preview = document.getElementById("preview");
const titleEl = document.getElementById("title");
const metaEl = document.getElementById("meta");
const thumbEl = document.getElementById("thumb");
const progressCard = document.getElementById("progressCard");
const progressText = document.getElementById("progressText");
const progressPct = document.getElementById("progressPct");
const barFill = document.getElementById("barFill");
const filesEl = document.getElementById("files");
const emptyEl = document.getElementById("empty");

function showError(message) {
  errorEl.hidden = !message;
  errorEl.textContent = message || "";
}

function setBusy(busy) {
  infoBtn.disabled = busy;
  downloadBtn.disabled = busy;
}

async function post(path, body) {
  const res = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.error || "請求失敗");
  }
  return data;
}

function renderPreview(info) {
  preview.hidden = false;
  titleEl.textContent = info.title || "未命名影片";
  const bits = [
    info.uploader,
    info.duration_label,
    info.filesize_label,
    info.ext ? info.ext.toUpperCase() : null,
    info.source === "direct" ? "直接檔案" : "網頁影片",
  ].filter(Boolean);
  metaEl.textContent = bits.join(" · ");
  if (info.thumbnail) {
    thumbEl.src = info.thumbnail;
    thumbEl.hidden = false;
  } else {
    thumbEl.hidden = true;
    thumbEl.removeAttribute("src");
  }
}

function setProgress(job) {
  progressCard.hidden = false;
  const pct = job.percent == null ? 0 : Math.max(0, Math.min(100, job.percent));
  progressText.textContent = job.message || job.status;
  progressPct.textContent = job.percent == null ? "…" : `${pct.toFixed(0)}%`;
  barFill.style.width = `${pct}%`;
}

async function refreshFiles() {
  const res = await fetch("/api/files");
  const data = await res.json();
  const files = data.files || [];
  filesEl.innerHTML = "";
  emptyEl.hidden = files.length > 0;
  for (const file of files) {
    const li = document.createElement("li");
    const link = document.createElement("a");
    link.href = `/files/${encodeURIComponent(file.name)}`;
    link.textContent = file.name;
    const size = document.createElement("span");
    size.textContent = file.size_label;
    li.append(link, size);
    filesEl.append(li);
  }
}

async function poll(jobId) {
  while (true) {
    const res = await fetch(`/api/jobs/${jobId}`);
    const job = await res.json();
    if (!res.ok) {
      throw new Error(job.error || "無法取得進度");
    }
    setProgress(job);
    if (job.status === "done") {
      await refreshFiles();
      return;
    }
    if (job.status === "error") {
      throw new Error(job.error || "下載失敗");
    }
    await new Promise((resolve) => setTimeout(resolve, 400));
  }
}

infoBtn.addEventListener("click", async () => {
  showError("");
  setBusy(true);
  try {
    const info = await post("/api/info", { url: urlInput.value });
    renderPreview(info);
  } catch (err) {
    showError(err.message);
  } finally {
    setBusy(false);
  }
});

downloadBtn.addEventListener("click", async () => {
  showError("");
  setBusy(true);
  try {
    const job = await post("/api/download", { url: urlInput.value });
    setProgress(job);
    await poll(job.id);
  } catch (err) {
    showError(err.message);
  } finally {
    setBusy(false);
  }
});

refreshBtn.addEventListener("click", () => {
  refreshFiles().catch((err) => showError(err.message));
});

urlInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter") {
    downloadBtn.click();
  }
});

refreshFiles().catch((err) => showError(err.message));
