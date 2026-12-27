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

const SAMPLE_VERSION = 11;
const SAMPLE_PERSON = "./samples/person.jpg";
const SAMPLE_GARMENTS = [
  { id: "sample-cream-jacket", name: "奶油色外套", category: "outer", occasion: "daily", season: "all", src: "./samples/outer-cream-jacket.jpg", thumb: "./samples/look-cream.jpg", fit: "cover" },
  { id: "sample-white-shirt", name: "白色襯衫", category: "top", occasion: "work", season: "all", src: "./samples/top-white-shirt.jpg", thumb: "./samples/look-trousers.jpg", fit: "cover" },
  { id: "sample-white-tee", name: "白色短T", category: "top", occasion: "daily", season: "warm", src: "./samples/top-white-tee.png", thumb: "./samples/look-casual.jpg", fit: "cover", overlay: true },
  { id: "sample-blue-jeans", name: "丹寧牛仔褲", category: "bottom", occasion: "daily", season: "all", src: "./samples/bottom-blue-jeans.jpg", thumb: "./samples/look-shirt-jeans.jpg", fit: "cover" },
  { id: "sample-light-jeans", name: "淺色牛仔褲", category: "bottom", occasion: "daily", season: "all", src: "./samples/bottom-light-jeans.jpg", thumb: "./samples/look-casual.jpg", fit: "cover" },
  { id: "sample-black-trousers", name: "深藍長褲", category: "bottom", occasion: "work", season: "all", src: "./samples/bottom-black-trousers.jpg", thumb: "./samples/look-trousers.jpg", fit: "cover" },
  { id: "sample-black-blazer", name: "黑色西裝外套", category: "outer", occasion: "formal", season: "all", src: "./samples/outer-black-blazer.jpg", thumb: "./samples/look-work.jpg", fit: "cover" },
  { id: "sample-beige-blazer", name: "米色西裝外套", category: "outer", occasion: "date", season: "warm", src: "./samples/outer-beige-blazer.jpg", thumb: "./samples/look-beige.jpg", fit: "cover" },
  { id: "sample-white-blazer", name: "白色西裝外套", category: "outer", occasion: "work", season: "all", src: "./samples/outer-white-blazer.jpg", thumb: "./samples/look-white-blazer.jpg", fit: "cover" },
  { id: "sample-beige-set", name: "米色套裝", category: "dress", occasion: "date", season: "warm", src: "./samples/dress-beige-set.jpg", thumb: "./samples/look-beige-set.jpg", fit: "cover" },
  { id: "sample-black-coat", name: "黑色大衣", category: "outer", occasion: "formal", season: "cold", src: "./samples/outer-black-coat.jpg", thumb: "./samples/look-coat.jpg", fit: "cover" },
  { id: "sample-camel-coat", name: "駝色大衣", category: "outer", occasion: "work", season: "cold", src: "./samples/outer-camel-coat.jpg", thumb: "./samples/look-camel.jpg", fit: "cover" },
  { id: "sample-floral-dress", name: "紅色碎花洋裝", category: "dress", occasion: "date", season: "warm", src: "./samples/dress-floral.jpg", thumb: "./samples/look-dress.jpg", fit: "cover" },
  { id: "sample-gold-gown", name: "金色禮服", category: "dress", occasion: "formal", season: "all", src: "./samples/dress-gold.jpg", thumb: "./samples/look-evening.jpg", fit: "cover" },
  { id: "sample-white-shoes", name: "白球鞋", category: "shoes", occasion: "daily", season: "all", src: "./samples/shoes-white.jpg", thumb: "./samples/look-casual.jpg", fit: "cover" },
  { id: "sample-black-boots", name: "黑色短靴", category: "shoes", occasion: "formal", season: "cold", src: "./samples/shoes-black-boots.jpg", thumb: "./samples/look-coat.jpg", fit: "cover" },
];

const SAMPLE_OVERLAY = new Set(SAMPLE_GARMENTS.filter((item) => item.overlay).map((item) => item.id));
const SAMPLE_THUMBS = Object.fromEntries(SAMPLE_GARMENTS.map((item) => [item.id, item.thumb]));
const SAMPLE_THUMB_FIT = Object.fromEntries(SAMPLE_GARMENTS.map((item) => [item.id, item.fit]));
const SAMPLE_ORDER = SAMPLE_GARMENTS.map((item) => item.id);

const LOOK_BOOK = [
  {
    id: "look-cream",
    title: "奶油色套裝",
    src: "./samples/look-cream.jpg",
    pieces: ["sample-cream-jacket"],
  },
  {
    id: "look-white-blazer",
    title: "白色西裝外套",
    src: "./samples/look-white-blazer.jpg",
    pieces: ["sample-white-blazer"],
  },
  {
    id: "look-beige",
    title: "米色西裝外套",
    src: "./samples/look-beige.jpg",
    pieces: ["sample-beige-blazer"],
  },
  {
    id: "look-beige-set",
    title: "米色套裝",
    src: "./samples/look-beige-set.jpg",
    pieces: ["sample-beige-set"],
  },
  {
    id: "look-work",
    title: "黑色西裝套裝",
    src: "./samples/look-work.jpg",
    pieces: ["sample-black-blazer", "sample-black-trousers"],
  },
  {
    id: "look-trousers",
    title: "白襯衫長褲",
    src: "./samples/look-trousers.jpg",
    pieces: ["sample-white-shirt", "sample-black-trousers"],
  },
  {
    id: "look-shirt-jeans",
    title: "白襯衫丹寧褲",
    src: "./samples/look-shirt-jeans.jpg",
    pieces: ["sample-white-shirt", "sample-blue-jeans"],
  },
  {
    id: "look-casual",
    title: "白T牛仔褲",
    src: "./samples/look-casual.jpg",
    pieces: ["sample-white-tee", "sample-light-jeans", "sample-white-shoes"],
  },
  {
    id: "look-camel",
    title: "駝色大衣",
    src: "./samples/look-camel.jpg",
    pieces: ["sample-camel-coat"],
  },
  {
    id: "look-coat",
    title: "黑色大衣",
    src: "./samples/look-coat.jpg",
    pieces: ["sample-black-coat", "sample-black-boots"],
  },
  {
    id: "look-dress",
    title: "紅色碎花洋裝",
    src: "./samples/look-dress.jpg",
    pieces: ["sample-floral-dress"],
  },
  {
    id: "look-evening",
    title: "金色禮服",
    src: "./samples/look-evening.jpg",
    pieces: ["sample-gold-gown"],
  },
];

const LAYER_ORDER = ["bottom", "dress", "top", "outer", "shoes", "accessory"];

const state = {
  personUrl: "",
  personImage: null,
  personIsSample: true,
  pose: fallbackPose(),
  skin: null,
  garments: [],
  looks: [],
  lookImages: {},
  outfit: {},
  layers: {},
  ready: false,
  activeCategory: "top",
  cutout: 54,
  occasion: "daily",
  season: "all",
  dragging: null,
  objectUrls: [],
};

const els = {
  stage: document.getElementById("stage"),
  stageEmpty: document.getElementById("stage-empty"),
  stageTitle: document.getElementById("stage-title"),
  poseStatus: document.getElementById("pose-status"),
  lookRail: document.getElementById("look-rail"),
  outfitStrip: document.getElementById("outfit-strip"),
  lookReference: document.getElementById("look-reference"),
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
  fitHint: document.getElementById("fit-hint"),
  sideTitle: document.getElementById("side-title"),
  sideCard: document.querySelector(".side-card"),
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

function isSampleId(id) {
  return String(id || "").startsWith("sample-");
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
    sample: Boolean(raw.sample || isSampleId(raw.id)),
    thumbUrl: SAMPLE_THUMBS[raw.id] || url,
    thumbFit: SAMPLE_THUMB_FIT[raw.id] || "contain",
    overlay: raw.overlay === true || SAMPLE_OVERLAY.has(raw.id),
  };
}

async function seedIfNeeded() {
  const version = await kvGet("sampleVersion");
  const garments = await listGarments();
  if (version === SAMPLE_VERSION && garments.length) return;

  for (const garment of garments) {
    if (garment.sample || isSampleId(garment.id)) await deleteGarment(garment.id);
  }

  const personBlob = await blobFromSrc(SAMPLE_PERSON);
  await kvSet("person", personBlob);
  await kvSet("personSample", true);
  for (const sample of SAMPLE_GARMENTS) {
    const blob = await blobFromSrc(sample.src);
    await saveGarment({ ...sample, blob, sample: true });
  }
  await kvSet("sampleVersion", SAMPLE_VERSION);
  await kvSet("seeded", true);
}

async function loadLookImages() {
  state.lookImages = {};
  for (const look of LOOK_BOOK) {
    state.lookImages[look.id] = await loadImage(look.src);
  }
}

async function loadPerson() {
  const blob = await kvGet("person");
  state.personIsSample = Boolean(await kvGet("personSample"));
  if (!blob) {
    state.personUrl = "";
    state.personImage = null;
    els.stageEmpty.hidden = false;
    return;
  }
  state.personUrl = rememberUrl(blobToUrl(blob));
  state.personImage = await loadImage(state.personUrl);
  els.stageEmpty.hidden = true;
  if (state.personIsSample) {
    state.pose = fallbackPose();
  } else {
    els.poseStatus.textContent = "正在辨識身體位置…";
    state.pose = await detectPose(state.personImage);
  }
  state.skin = sampleSkinTone(state.personImage, state.pose);
  els.paletteHint.textContent = `目前依${state.skin.label}與衣櫥顏色推薦。暖膚色較適合駝、紅、綠；冷膚色較適合藍、白、黑。`;
  updateStageCopy();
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

function selectedIds() {
  return Object.values(state.outfit).filter(Boolean);
}

function matchLook(ids = selectedIds(), { requireSamplePerson = true } = {}) {
  if (requireSamplePerson && !state.personIsSample) return null;
  if (ids.some((id) => !isSampleId(id))) return null;
  if (!ids.length) return null;

  let best = null;
  let bestScore = -Infinity;
  for (const look of LOOK_BOOK) {
    const overlap = look.pieces.filter((id) => ids.includes(id)).length;
    if (!overlap) continue;
    const extra = ids.filter((id) => !look.pieces.includes(id)).length;
    const missing = look.pieces.filter((id) => !ids.includes(id)).length;
    const selectedTop = ids.find((id) => garmentById(id)?.category === "top" || garmentById(id)?.category === "dress");
    const selectedBottom = ids.find((id) => garmentById(id)?.category === "bottom");
    const selectedOuter = ids.find((id) => garmentById(id)?.category === "outer");
    let score = overlap * 20 - extra * 2 - missing;
    if (selectedTop && look.pieces.includes(selectedTop)) score += 8;
    if (selectedBottom && look.pieces.includes(selectedBottom)) score += 6;
    if (selectedOuter && look.pieces.includes(selectedOuter)) score += 8;
    if (score > bestScore) {
      bestScore = score;
      best = look;
    }
  }
  return best;
}

function currentLook() {
  return matchLook();
}

function lookForPieces(pieces) {
  return matchLook(
    pieces.map((piece) => piece.id),
    { requireSamplePerson: false },
  );
}

function updateStageCopy() {
  const look = currentLook();
  if (look) {
    els.stageTitle.textContent = look.title;
    els.poseStatus.textContent = `示範造型 · ${state.skin?.label || "已準備"}`;
    els.sideTitle.textContent = "這套造型";
    els.fitHint.textContent = "示範衣櫥會直接換成整套造型照。點上方造型，或到衣櫥挑單品。";
    els.sideCard.classList.add("look-mode");
    document.querySelector(".stage-card")?.classList.add("look-mode");
    return;
  }
  document.querySelector(".stage-card")?.classList.remove("look-mode");
  els.stageTitle.textContent = "試穿台";
  els.sideTitle.textContent = "調整衣服";
  els.poseStatus.textContent =
    state.pose.source === "mediapipe"
      ? `已對位身體 · ${state.skin?.label || ""}`
      : `使用全身比例對位 · ${state.skin?.label || ""}`;
  els.fitHint.textContent = "你自己上傳的衣服會疊在人物照片上，可拖曳、縮放對準身體。";
  els.sideCard.classList.remove("look-mode");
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

function wearLook(look, { silent } = {}) {
  state.outfit = {};
  for (const id of look.pieces) {
    const garment = garmentById(id);
    if (!garment) continue;
    state.outfit[garment.category] = garment.id;
    applyFit(garment);
  }
  state.activeCategory = garmentById(look.pieces[0])?.category || "top";
  renderAll();
  if (!silent) toast(`已換上 ${look.title}`);
}

function drawImageContain(img) {
  const canvas = els.stage;
  const w = canvas.width;
  const h = canvas.height;
  ctx.fillStyle = "#efe8df";
  ctx.fillRect(0, 0, w, h);
  const scale = Math.min(w / img.width, h / img.height);
  const dw = img.width * scale;
  const dh = img.height * scale;
  const dx = (w - dw) / 2;
  const dy = (h - dh) / 2;
  ctx.drawImage(img, dx, dy, dw, dh);
}

function drawStage({ guides = true } = {}) {
  const canvas = els.stage;
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  const look = currentLook();
  if (look && state.lookImages[look.id]) {
    drawImageContain(state.lookImages[look.id]);
    return;
  }

  ctx.fillStyle = "#f7f1ea";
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
    if (!state.personIsSample && garment.sample && !garment.overlay) {
      layer._box = null;
      continue;
    }
    const box = toCanvas(layer);
    ctx.save();
    ctx.translate(box.x, box.y);
    ctx.rotate(box.rotation);
    ctx.drawImage(garment.cutout, -box.w / 2, -box.h / 2, box.w, box.h);
    if (guides && state.activeCategory === category) {
      ctx.strokeStyle = "rgba(216, 180, 138, 0.95)";
      ctx.lineWidth = 3;
      ctx.strokeRect(-box.w / 2, -box.h / 2, box.w, box.h);
    }
    ctx.restore();
    layer._box = box;
    layer._origin = { dx, dy, dw, dh };
  }
}

function renderLookRail() {
  const active = currentLook()?.id;
  els.lookRail.hidden = !state.personIsSample;
  if (!state.personIsSample) {
    els.lookRail.innerHTML = "";
    return;
  }
  els.lookRail.innerHTML = LOOK_BOOK.map((look) => {
    return `<button class="look-chip ${active === look.id ? "active" : ""}" data-look="${look.id}" type="button">
      <img src="${look.src}" alt="${escapeHtml(look.title)}" />
      <span>${escapeHtml(look.title)}</span>
    </button>`;
  }).join("");
}

function renderLookReference() {
  if (!els.lookReference) return;
  const samplePieces = LAYER_ORDER.map((category) => garmentById(state.outfit[category])).filter((item) => item?.sample);
  const show = !state.personIsSample && samplePieces.length > 0;
  els.lookReference.hidden = !show;
  if (!show) {
    els.lookReference.innerHTML = "";
    return;
  }
  const look = matchLook(samplePieces.map((item) => item.id), { requireSamplePerson: false });
  const src = look?.src || samplePieces[0].thumbUrl;
  const title = look?.title || samplePieces.map((item) => item.name).join("、");
  els.lookReference.innerHTML = `<div class="reference-copy"><strong>示範參考</strong><span>${escapeHtml(title)}</span></div><img src="${src}" alt="${escapeHtml(title)}" />`;
}

function renderOutfitStrip() {
  const categories = ["top", "bottom", "dress", "outer", "shoes", "accessory"];
  els.outfitStrip.innerHTML = categories
    .map((category) => {
      const garment = garmentById(state.outfit[category]);
      const fit = garment?.thumbFit === "cover" ? "cover-thumb" : "contain-thumb";
      const thumb = garment ? `<img class="${fit}" src="${garment.thumbUrl || garment.url}" alt="${escapeHtml(garment.name)}" />` : "";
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
        <img class="${item.thumbFit === "cover" ? "cover-thumb" : "contain-thumb"}" src="${item.thumbUrl || item.url}" alt="${escapeHtml(item.name)}" />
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

function sampleAdvice() {
  return LOOK_BOOK.map((look) => {
    const pieces = look.pieces.map((id) => garmentById(id)).filter(Boolean);
    if (!pieces.length) return null;
    const exactHits = pieces.filter((piece) => piece.occasion === state.occasion).length;
    const dailyHits = pieces.filter((piece) => piece.occasion === "daily").length;
    const seasonHits = pieces.filter((piece) => state.season === "all" || piece.season === "all" || piece.season === state.season).length;
    const occasionScore = exactHits * 12 + (state.occasion === "daily" ? dailyHits * 4 : 0);
    const score = Math.max(68, Math.min(94, 68 + occasionScore + seasonHits * 3));
    const reasons = [
      `${look.title}是完整造型，顏色和比例都已經配好。`,
      pieces.some((piece) => piece.occasion === state.occasion)
        ? `這套本身就適合${OCCASION_LABELS[state.occasion]}。`
        : `這套偏日常，穿去${OCCASION_LABELS[state.occasion]}也可以。`,
    ];
    if (state.skin) reasons.push(`你目前是${state.skin.label}，可先用這套當底，再依膚色微調配件。`);
    return {
      id: look.id,
      lookId: look.id,
      score,
      pieces,
      title: look.title,
      reasons,
    };
  })
    .filter(Boolean)
    .sort((a, b) => b.score - a.score)
    .slice(0, 8);
}

function renderAdvice() {
  const sampleOnly = state.personIsSample && state.garments.every((item) => item.sample);
  const outfits = sampleOnly
    ? sampleAdvice()
    : recommendOutfits(state.garments, {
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
      const look = LOOK_BOOK.find((item) => item.id === outfit.lookId) || lookForPieces(outfit.pieces);
      const hero = look
        ? `<img class="advice-hero" src="${look.src}" alt="${escapeHtml(look.title)}" />`
        : "";
      const thumbs = outfit.pieces
        .map((piece) => `<img class="${piece.thumbFit === "cover" ? "cover-thumb" : "contain-thumb"}" src="${piece.thumbUrl || piece.url}" alt="${escapeHtml(piece.name)}" />`)
        .join("");
      const reasons = outfit.reasons.map((reason) => `<li>${escapeHtml(reason)}</li>`).join("");
      return `<article class="advice-item">
        ${hero}
        <div class="advice-score"><strong>${escapeHtml(look?.title || outfit.title)}</strong><span class="score-pill">${outfit.score} 分</span></div>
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
  updateStageCopy();
  renderLookRail();
  renderOutfitStrip();
  renderLookReference();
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
  if (currentLook()) return null;
  for (const category of [...LAYER_ORDER].reverse()) {
    const id = state.outfit[category];
    const garment = id ? garmentById(id) : null;
    const layer = id ? state.layers[id] : null;
    if (!state.personIsSample && garment?.sample && !garment.overlay) continue;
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
  records.sort((a, b) => {
    const ai = SAMPLE_ORDER.indexOf(a.id);
    const bi = SAMPLE_ORDER.indexOf(b.id);
    if (ai === -1 && bi === -1) return 0;
    if (ai === -1) return -1;
    if (bi === -1) return 1;
    return ai - bi;
  });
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
  await kvSet("personSample", false);
  await loadPerson();
  state.outfit = {};
  state.layers = {};
  renderAll();
  toast("人物已更新，可以開始挑衣服");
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
  if (!state.personImage && !currentLook()) {
    toast("請先上傳人物");
    return;
  }
  drawStage({ guides: false });
  const preview = els.stage.toDataURL("image/jpeg", 0.86);
  drawStage();
  const look = currentLook();
  const names = LAYER_ORDER.map((category) => garmentById(state.outfit[category])?.name).filter(Boolean);
  const record = {
    id: uid("look"),
    name: look?.title || names.join(" ＋ ") || "未命名造型",
    preview,
    createdAt: Date.now(),
  };
  await saveLook(record);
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
    wearLook(LOOK_BOOK[0], { silent: true });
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

  els.lookRail.addEventListener("click", (event) => {
    const btn = event.target.closest("[data-look]");
    if (!btn) return;
    if (!state.ready) return;
    const look = LOOK_BOOK.find((item) => item.id === btn.dataset.look);
    if (look) wearLook(look);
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
    const look = LOOK_BOOK.find((item) => item.id === outfit.lookId);
    if (look && state.personIsSample) {
      wearLook(look);
      document.querySelector('[data-panel="fit"]').click();
      return;
    }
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

async function previewDefaultLook() {
  if ((await kvGet("personSample")) === false) return;
  const look = LOOK_BOOK[0];
  if (!state.lookImages[look.id]) state.lookImages[look.id] = await loadImage(look.src);
  state.personIsSample = true;
  state.outfit = {};
  for (const id of look.pieces) {
    const sample = SAMPLE_GARMENTS.find((item) => item.id === id);
    if (sample) state.outfit[sample.category] = sample.id;
  }
  state.activeCategory = SAMPLE_GARMENTS.find((item) => item.id === look.pieces[0])?.category || "outer";
  els.stageEmpty.hidden = true;
  updateStageCopy();
  renderLookRail();
  drawStage();
}

async function init() {
  bindEvents();
  await previewDefaultLook();
  await seedIfNeeded();
  await loadLookImages();
  await loadPerson();
  await refreshGarments();
  await refreshLooks();
  wearLook(LOOK_BOOK[0], { silent: true });
  state.ready = true;
}

init().catch((error) => {
  console.error(error);
  toast("試衣間載入失敗，請重新整理");
});
