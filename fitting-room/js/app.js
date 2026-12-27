import {
  clearAll,
  deleteGarment,
  deleteLook,
  kvGet,
  kvSet,
  listGarments,
  listLooks,
  saveGarment,
  saveLook,
} from "./storage.js";
import { recommendOutfits } from "./recommend.js";
import {
  blobToUrl,
  CATEGORY_LABELS,
  cutoutGarment,
  detectPose,
  extractPalette,
  fallbackPose,
  fileToResizedBlob,
  fitLayer,
  loadImage,
  OCCASION_LABELS,
  sampleSkinTone,
  SEASON_LABELS,
} from "./vision.js";

const SAMPLE_PERSON = "./samples/person.png";
const SAMPLE_GARMENTS = [
  { id: "sample-ivory-tee", name: "米白短T", category: "top", occasion: "daily", season: "warm", src: "./samples/top-ivory-tee.png" },
  { id: "sample-navy-tee", name: "海軍藍條紋T", category: "top", occasion: "daily", season: "warm", src: "./samples/top-navy-tee.png" },
  { id: "sample-white-shirt", name: "白色襯衫", category: "top", occasion: "work", season: "all", src: "./samples/top-white-shirt.png" },
  { id: "sample-camel-coat", name: "駝色大衣", category: "outer", occasion: "work", season: "cold", src: "./samples/outer-camel-coat.png" },
  { id: "sample-black-blazer", name: "黑色西裝外套", category: "outer", occasion: "formal", season: "all", src: "./samples/outer-black-blazer.png" },
  { id: "sample-black-trousers", name: "黑色長褲", category: "bottom", occasion: "work", season: "all", src: "./samples/bottom-black-trousers.png" },
  { id: "sample-denim", name: "牛仔褲", category: "bottom", occasion: "daily", season: "all", src: "./samples/bottom-denim.png" },
  { id: "sample-wine-skirt", name: "酒紅裙", category: "bottom", occasion: "date", season: "warm", src: "./samples/bottom-wine-skirt.png" },
  { id: "sample-olive-dress", name: "橄欖綠洋裝", category: "dress", occasion: "date", season: "warm", src: "./samples/dress-olive.png" },
  { id: "sample-white-shoes", name: "白球鞋", category: "shoes", occasion: "daily", season: "all", src: "./samples/shoes-white.png" },
  { id: "sample-brown-shoes", name: "棕皮鞋", category: "shoes", occasion: "work", season: "all", src: "./samples/shoes-brown.png" },
  { id: "sample-red-scarf", name: "紅色圍巾", category: "accessory", occasion: "daily", season: "cold", src: "./samples/acc-red-scarf.png" },
];

const LAYER_ORDER = ["bottom", "dress", "top", "outer", "shoes", "accessory"];

const state = {
  personUrl: "",
  personImage: null,
  pose: fallbackPose(),
  skin: null,
  garments: [],
  looks: [],
  outfit: {},
  layers: {},
  activeCategory: "top",
  cutout: 36,
  occasion: "daily",
  season: "all",
  dragging: null,
  objectUrls: [],
};

const els = {
  stage: document.getElementById("stage"),
  stageEmpty: document.getElementById("stage-empty"),
  poseStatus: document.getElementById("pose-status"),
  outfitStrip: document.getElementById("outfit-strip"),
  wardrobeGrid: document.getElementById("wardrobe-grid"),
  adviceList: document.getElementById("advice-list"),
  looksGrid: document.getElementById("looks-grid"),
  categoryFilters: document.getElementById("category-filters"),
  occasionFilters: document.getElementById("occasion-filters"),
  seasonFilters: document.getElementById("season-filters"),
  activeLayerLabel: document.getElementById("active-layer-label"),
  scaleSlider: document.getElementById("scale-slider"),
  rotateSlider: document.getElementById("rotate-slider"),
  cutoutSlider: document.getElementById("cutout-slider"),
  scaleValue: document.getElementById("scale-value"),
  rotateValue: document.getElementById("rotate-value"),
  cutoutValue: document.getElementById("cutout-value"),
  paletteHint: document.getElementById("palette-hint"),
  toast: document.getElementById("toast"),
  personInput: document.getElementById("person-input"),
  garmentInput: document.getElementById("garment-input"),
};

const ctx = els.stage.getContext("2d");

function toast(message) {
  els.toast.textContent = message;
  els.toast.classList.add("show");
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => els.toast.classList.remove("show"), 1800);
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function uid(prefix) {
  return `${prefix}-${Date.now()}-${Math.random().toString(16).slice(2, 8)}`;
}

function rememberUrl(url) {
  if (url.startsWith("blob:")) state.objectUrls.push(url);
  return url;
}

async function blobFromSrc(src) {
  const res = await fetch(src);
  return res.blob();
}

async function prepareGarmentRecord(raw) {
  const blob = raw.blob || (await blobFromSrc(raw.src));
  const url = rememberUrl(blobToUrl(blob));
  const image = await loadImage(url);
  const cutout = cutoutGarment(image, state.cutout);
  const palette = extractPalette(cutout);
  return {
    id: raw.id,
    name: raw.name,
    category: raw.category,
    occasion: raw.occasion,
    season: raw.season,
    blob,
    url,
    image,
    cutout,
    palette,
    sample: Boolean(raw.sample || String(raw.id).startsWith("sample-")),
  };
}

async function seedIfNeeded() {
  const seeded = await kvGet("seeded");
  const garments = await listGarments();
  if (seeded && garments.length) return;
  const personBlob = await blobFromSrc(SAMPLE_PERSON);
  await kvSet("person", personBlob);
  for (const sample of SAMPLE_GARMENTS) {
    const blob = await blobFromSrc(sample.src);
    await saveGarment({ ...sample, blob, sample: true });
  }
  await kvSet("seeded", true);
}

async function loadPerson() {
  const blob = await kvGet("person");
  if (!blob) {
    state.personUrl = "";
    state.personImage = null;
    els.stageEmpty.hidden = false;
    return;
  }
  state.personUrl = rememberUrl(blobToUrl(blob));
  state.personImage = await loadImage(state.personUrl);
  els.stageEmpty.hidden = true;
  els.poseStatus.textContent = "正在辨識身體位置…";
  state.pose = await detectPose(state.personImage);
  state.skin = sampleSkinTone(state.personImage, state.pose);
  els.poseStatus.textContent =
    state.pose.source === "mediapipe"
      ? `已對位身體 · ${state.skin.label}`
      : `使用全身比例對位 · ${state.skin.label}`;
  els.paletteHint.textContent = `目前依${state.skin.label}與衣櫥顏色推薦。暖膚色較適合駝、紅、綠；冷膚色較適合藍、白、黑。`;
}

function garmentById(id) {
  return state.garments.find((item) => item.id === id);
}

function currentLayer() {
  const id = state.outfit[state.activeCategory];
  return id ? state.layers[id] : null;
}

function applyFit(garment) {
  const aspect = garment.cutout.width / Math.max(1, garment.cutout.height);
  state.layers[garment.id] = fitLayer(garment.category, state.pose, aspect);
}

function wearGarment(garment, { silent } = {}) {
  if (garment.category === "dress") {
    delete state.outfit.top;
    delete state.outfit.bottom;
  }
  if (garment.category === "top" || garment.category === "bottom") {
    delete state.outfit.dress;
  }
  state.outfit[garment.category] = garment.id;
  if (!state.layers[garment.id]) applyFit(garment);
  state.activeCategory = garment.category;
  renderAll();
  if (!silent) toast(`已試穿 ${garment.name}`);
}

function drawStage({ guides = true } = {}) {
  const canvas = els.stage;
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "#e4dbd0";
  ctx.fillRect(0, 0, w, h);

  if (!state.personImage) return;

  const img = state.personImage;
  const scale = Math.min(w / img.width, h / img.height);
  const dw = img.width * scale;
  const dh = img.height * scale;
  const dx = (w - dw) / 2;
  const dy = (h - dh) / 2;
  ctx.drawImage(img, dx, dy, dw, dh);

  const toCanvas = (layer) => ({
    x: dx + layer.x * dw,
    y: dy + layer.y * dh,
    w: layer.width * dw * layer.scale,
    h: layer.height * dh * layer.scale,
    rotation: (layer.rotation * Math.PI) / 180,
  });

  for (const category of LAYER_ORDER) {
    const id = state.outfit[category];
    const garment = id ? garmentById(id) : null;
    const layer = id ? state.layers[id] : null;
    if (!garment || !layer) continue;
    const box = toCanvas(layer);
    ctx.save();
    ctx.translate(box.x, box.y);
    ctx.rotate(box.rotation);
    ctx.drawImage(garment.cutout, -box.w / 2, -box.h / 2, box.w, box.h);
    if (guides && state.activeCategory === category) {
      ctx.strokeStyle = "rgba(143, 67, 48, 0.9)";
      ctx.lineWidth = 3;
      ctx.strokeRect(-box.w / 2, -box.h / 2, box.w, box.h);
    }
    ctx.restore();
    layer._box = box;
    layer._origin = { dx, dy, dw, dh };
  }
}

function renderOutfitStrip() {
  const categories = ["top", "bottom", "dress", "outer", "shoes", "accessory"];
  els.outfitStrip.innerHTML = categories
    .map((category) => {
      const garment = garmentById(state.outfit[category]);
      const thumb = garment ? `<img src="${garment.url}" alt="${escapeHtml(garment.name)}" />` : "";
      return `<button class="slot ${state.activeCategory === category ? "active" : ""}" data-category="${category}" type="button">${thumb}<span>${CATEGORY_LABELS[category]}</span></button>`;
    })
    .join("");
}

function renderCategoryFilters() {
  els.categoryFilters.innerHTML = Object.entries(CATEGORY_LABELS)
    .map(
      ([key, label]) =>
        `<button class="chip ${state.activeCategory === key ? "active" : ""}" data-category="${key}" type="button">${label}</button>`,
    )
    .join("");
}

function renderWardrobe() {
  els.wardrobeGrid.innerHTML = state.garments
    .map((item) => {
      const tags = [CATEGORY_LABELS[item.category], OCCASION_LABELS[item.occasion], SEASON_LABELS[item.season]]
        .map((tag) => `<span class="tag">${tag}</span>`)
        .join("");
      const colors = (item.palette || [])
        .slice(0, 3)
        .map((c) => `<span class="tag">${c.name}</span>`)
        .join("");
      return `<article class="item-card">
        <img src="${item.url}" alt="${escapeHtml(item.name)}" />
        <div class="item-meta">
          <h3>${escapeHtml(item.name)}</h3>
          <div class="muted">${CATEGORY_LABELS[item.category]}</div>
          <div class="tag-row">${tags}${colors}</div>
          <div class="item-actions">
            <button class="solid" data-wear="${item.id}" type="button">試穿</button>
            <button class="ghost" data-delete="${item.id}" type="button">刪除</button>
          </div>
        </div>
      </article>`;
    })
    .join("");
}

function renderAdvice() {
  const outfits = recommendOutfits(state.garments, {
    occasion: state.occasion,
    season: state.season,
    skin: state.skin,
  });
  if (!outfits.length) {
    els.adviceList.innerHTML = `<p class="hint">衣櫥裡還沒有足夠的單品。先上傳上衣和下身，或一件洋裝。</p>`;
    return;
  }
  els.adviceList.innerHTML = outfits
    .map((outfit) => {
      const thumbs = outfit.pieces
        .map((piece) => `<img src="${piece.url}" alt="${escapeHtml(piece.name)}" />`)
        .join("");
      const reasons = outfit.reasons.map((reason) => `<li>${escapeHtml(reason)}</li>`).join("");
      return `<article class="advice-item">
        <div class="advice-score"><strong>${escapeHtml(outfit.title)}</strong><span class="score-pill">${outfit.score} 分</span></div>
        <div class="advice-thumbs">${thumbs}</div>
        <div class="advice-body">
          <ul class="reason-list">${reasons}</ul>
          <div class="advice-actions">
            <button class="solid" data-try-outfit="${outfit.id}" type="button">試穿這套</button>
          </div>
        </div>
      </article>`;
    })
    .join("");
  state.latestAdvice = outfits;
}

function renderLooks() {
  if (!state.looks.length) {
    els.looksGrid.innerHTML = `<p class="hint">還沒有存下的造型。試穿後按右上角「存下這套」。</p>`;
    return;
  }
  els.looksGrid.innerHTML = state.looks
    .map(
      (look) => `<article class="look-card">
        <img src="${look.preview}" alt="${escapeHtml(look.name)}" />
        <div class="look-meta">
          <h3>${escapeHtml(look.name)}</h3>
          <div class="muted">${new Date(look.createdAt).toLocaleString("zh-TW")}</div>
          <div class="look-actions">
            <button class="ghost" data-delete-look="${look.id}" type="button">刪除</button>
          </div>
        </div>
      </article>`,
    )
    .join("");
}

function renderOccasionFilters() {
  els.occasionFilters.innerHTML = Object.entries(OCCASION_LABELS)
    .map(
      ([key, label]) =>
        `<button class="chip ${state.occasion === key ? "active" : ""}" data-occasion="${key}" type="button">${label}</button>`,
    )
    .join("");
  els.seasonFilters.innerHTML = Object.entries(SEASON_LABELS)
    .map(
      ([key, label]) =>
        `<button class="chip ${state.season === key ? "active" : ""}" data-season="${key}" type="button">${label}</button>`,
    )
    .join("");
}

function syncSliders() {
  const layer = currentLayer();
  els.activeLayerLabel.textContent = layer
    ? `${CATEGORY_LABELS[state.activeCategory]} · ${garmentById(state.outfit[state.activeCategory])?.name || ""}`
    : "尚未選取";
  els.scaleSlider.value = String(Math.round((layer?.scale || 1) * 100));
  els.rotateSlider.value = String(Math.round(layer?.rotation || 0));
  els.scaleValue.textContent = `${els.scaleSlider.value}%`;
  els.rotateValue.textContent = `${els.rotateSlider.value}°`;
  els.cutoutValue.textContent = String(state.cutout);
}

function renderAll() {
  renderOutfitStrip();
  renderCategoryFilters();
  renderWardrobe();
  renderOccasionFilters();
  renderAdvice();
  renderLooks();
  syncSliders();
  drawStage();
}

function canvasPoint(event) {
  const rect = els.stage.getBoundingClientRect();
  const x = ((event.clientX - rect.left) / rect.width) * els.stage.width;
  const y = ((event.clientY - rect.top) / rect.height) * els.stage.height;
  return { x, y };
}

function hitLayer(point) {
  for (const category of [...LAYER_ORDER].reverse()) {
    const id = state.outfit[category];
    const layer = id ? state.layers[id] : null;
    const box = layer?._box;
    if (!box) continue;
    if (Math.abs(point.x - box.x) <= box.w / 2 && Math.abs(point.y - box.y) <= box.h / 2) {
      return { category, layer };
    }
  }
  return null;
}

async function recutAllGarments() {
  for (const garment of state.garments) {
    garment.cutout = cutoutGarment(garment.image, state.cutout);
    garment.palette = extractPalette(garment.cutout);
  }
}

async function refreshGarments() {
  const records = await listGarments();
  state.garments = [];
  for (const record of records) {
    state.garments.push(await prepareGarmentRecord(record));
  }
}

async function refreshLooks() {
  state.looks = await listLooks();
}

async function handlePersonFile(file) {
  if (!file) return;
  const blob = await fileToResizedBlob(file, 1400);
  await kvSet("person", blob);
  await loadPerson();
  for (const garment of state.garments) {
    if (state.outfit[garment.category] === garment.id) applyFit(garment);
  }
  renderAll();
  toast("人物已更新");
}

async function handleGarmentFile(file) {
  if (!file) return;
  const name = document.getElementById("garment-name").value.trim() || file.name.replace(/\.[^.]+$/, "");
  const category = document.getElementById("garment-category").value;
  const occasion = document.getElementById("garment-occasion").value;
  const season = document.getElementById("garment-season").value;
  const blob = await fileToResizedBlob(file, 1200);
  const record = { id: uid("g"), name, category, occasion, season, blob, sample: false };
  await saveGarment(record);
  const prepared = await prepareGarmentRecord(record);
  state.garments.unshift(prepared);
  wearGarment(prepared);
  toast("衣服已加入衣櫥");
}

function downloadStage() {
  drawStage({ guides: false });
  const link = document.createElement("a");
  link.download = `fitting-room-${Date.now()}.png`;
  link.href = els.stage.toDataURL("image/png");
  link.click();
  drawStage();
}

async function saveCurrentLook() {
  if (!state.personImage) {
    toast("請先上傳人物");
    return;
  }
  drawStage({ guides: false });
  const preview = els.stage.toDataURL("image/jpeg", 0.86);
  drawStage();
  const names = LAYER_ORDER.map((category) => garmentById(state.outfit[category])?.name).filter(Boolean);
  const look = {
    id: uid("look"),
    name: names.join(" ＋ ") || "未命名造型",
    preview,
    createdAt: Date.now(),
  };
  await saveLook(look);
  await refreshLooks();
  renderLooks();
  toast("造型已存下");
}

function bindEvents() {
  document.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".nav-btn").forEach((el) => el.classList.toggle("active", el === btn));
      document.querySelectorAll(".panel").forEach((panel) => {
        panel.classList.toggle("active", panel.id === `panel-${btn.dataset.panel}`);
      });
    });
  });

  document.getElementById("btn-upload-person").addEventListener("click", () => els.personInput.click());
  document.getElementById("person-drop").addEventListener("click", () => els.personInput.click());
  document.getElementById("btn-upload-garment").addEventListener("click", () => els.garmentInput.click());
  els.personInput.addEventListener("change", (event) => handlePersonFile(event.target.files[0]));
  els.garmentInput.addEventListener("change", (event) => handleGarmentFile(event.target.files[0]));

  document.getElementById("btn-reset").addEventListener("click", async () => {
    await clearAll();
    state.outfit = {};
    state.layers = {};
    await seedIfNeeded();
    await loadPerson();
    await refreshGarments();
    await refreshLooks();
    renderAll();
    toast("已恢復示範衣櫥");
  });

  document.getElementById("btn-save-look").addEventListener("click", saveCurrentLook);
  document.getElementById("btn-download").addEventListener("click", downloadStage);
  document.getElementById("btn-clear-outfit").addEventListener("click", () => {
    state.outfit = {};
    renderAll();
  });
  document.getElementById("btn-autofit").addEventListener("click", () => {
    const garment = garmentById(state.outfit[state.activeCategory]);
    if (!garment) return;
    applyFit(garment);
    renderAll();
  });
  document.getElementById("btn-refresh-advice").addEventListener("click", renderAdvice);

  els.scaleSlider.addEventListener("input", () => {
    const layer = currentLayer();
    if (!layer) return;
    layer.scale = Number(els.scaleSlider.value) / 100;
    els.scaleValue.textContent = `${els.scaleSlider.value}%`;
    drawStage();
  });
  els.rotateSlider.addEventListener("input", () => {
    const layer = currentLayer();
    if (!layer) return;
    layer.rotation = Number(els.rotateSlider.value);
    els.rotateValue.textContent = `${els.rotateSlider.value}°`;
    drawStage();
  });
  els.cutoutSlider.addEventListener("change", async () => {
    state.cutout = Number(els.cutoutSlider.value);
    els.cutoutValue.textContent = String(state.cutout);
    await recutAllGarments();
    renderAll();
  });

  els.outfitStrip.addEventListener("click", (event) => {
    const btn = event.target.closest("[data-category]");
    if (!btn) return;
    state.activeCategory = btn.dataset.category;
    renderAll();
  });
  els.categoryFilters.addEventListener("click", (event) => {
    const btn = event.target.closest("[data-category]");
    if (!btn) return;
    state.activeCategory = btn.dataset.category;
    renderAll();
  });
  els.occasionFilters.addEventListener("click", (event) => {
    const btn = event.target.closest("[data-occasion]");
    if (!btn) return;
    state.occasion = btn.dataset.occasion;
    renderOccasionFilters();
    renderAdvice();
  });
  els.seasonFilters.addEventListener("click", (event) => {
    const btn = event.target.closest("[data-season]");
    if (!btn) return;
    state.season = btn.dataset.season;
    renderOccasionFilters();
    renderAdvice();
  });

  els.wardrobeGrid.addEventListener("click", async (event) => {
    const wearId = event.target.closest("[data-wear]")?.dataset.wear;
    const deleteId = event.target.closest("[data-delete]")?.dataset.delete;
    if (wearId) {
      const garment = garmentById(wearId);
      if (garment) {
        wearGarment(garment);
        document.querySelector('[data-panel="fit"]').click();
      }
    }
    if (deleteId) {
      await deleteGarment(deleteId);
      state.garments = state.garments.filter((item) => item.id !== deleteId);
      for (const [category, id] of Object.entries(state.outfit)) {
        if (id === deleteId) delete state.outfit[category];
      }
      renderAll();
    }
  });

  els.adviceList.addEventListener("click", (event) => {
    const outfitId = event.target.closest("[data-try-outfit]")?.dataset.tryOutfit;
    if (!outfitId) return;
    const outfit = (state.latestAdvice || []).find((item) => item.id === outfitId);
    if (!outfit) return;
    state.outfit = {};
    for (const piece of outfit.pieces) {
      state.outfit[piece.category] = piece.id;
      applyFit(piece);
    }
    state.activeCategory = outfit.pieces[0].category;
    renderAll();
    document.querySelector('[data-panel="fit"]').click();
    toast("已換上推薦穿搭");
  });

  els.looksGrid.addEventListener("click", async (event) => {
    const id = event.target.closest("[data-delete-look]")?.dataset.deleteLook;
    if (!id) return;
    await deleteLook(id);
    await refreshLooks();
    renderLooks();
  });

  els.stage.addEventListener("pointerdown", (event) => {
    const point = canvasPoint(event);
    const hit = hitLayer(point);
    if (!hit) return;
    state.activeCategory = hit.category;
    state.dragging = {
      category: hit.category,
      startX: point.x,
      startY: point.y,
      originX: hit.layer.x,
      originY: hit.layer.y,
      origin: hit.layer._origin,
    };
    els.stage.setPointerCapture(event.pointerId);
    syncSliders();
    drawStage();
  });

  els.stage.addEventListener("pointermove", (event) => {
    if (!state.dragging) return;
    const point = canvasPoint(event);
    const layer = currentLayer();
    if (!layer || !state.dragging.origin) return;
    layer.x = state.dragging.originX + (point.x - state.dragging.startX) / state.dragging.origin.dw;
    layer.y = state.dragging.originY + (point.y - state.dragging.startY) / state.dragging.origin.dh;
    drawStage();
  });

  const stopDrag = () => {
    state.dragging = null;
  };
  els.stage.addEventListener("pointerup", stopDrag);
  els.stage.addEventListener("pointercancel", stopDrag);

  ["dragover", "drop"].forEach((type) => {
    document.body.addEventListener(type, (event) => event.preventDefault());
  });
  document.body.addEventListener("drop", (event) => {
    const file = event.dataTransfer?.files?.[0];
    if (!file || !file.type.startsWith("image/")) return;
    if (!state.personImage) handlePersonFile(file);
    else handleGarmentFile(file);
  });
}

async function init() {
  bindEvents();
  await seedIfNeeded();
  await loadPerson();
  await refreshGarments();
  await refreshLooks();
  const firstTop = state.garments.find((item) => item.category === "top");
  const firstBottom = state.garments.find((item) => item.category === "bottom");
  if (firstTop) wearGarment(firstTop, { silent: true });
  if (firstBottom) wearGarment(firstBottom, { silent: true });
  renderAll();
}

init().catch((error) => {
  console.error(error);
  toast("試衣間載入失敗，請重新整理");
});
