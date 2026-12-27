const MEDIAPIPE_WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm";
const POSE_MODEL =
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task";

let poseLandmarker = null;
let poseLoadError = null;

export const CATEGORY_LABELS = {
  top: "上衣",
  bottom: "下身",
  dress: "洋裝",
  outer: "外套",
  shoes: "鞋子",
  accessory: "配件",
};

export const OCCASION_LABELS = {
  daily: "日常",
  work: "上班",
  date: "約會",
  sport: "運動",
  formal: "正式",
};

export const SEASON_LABELS = {
  all: "四季",
  warm: "春夏",
  cold: "秋冬",
};

export function fallbackPose() {
  return {
    source: "fallback",
    nose: { x: 0.5, y: 0.14 },
    leftShoulder: { x: 0.4, y: 0.27 },
    rightShoulder: { x: 0.6, y: 0.27 },
    leftHip: { x: 0.43, y: 0.51 },
    rightHip: { x: 0.57, y: 0.51 },
    leftKnee: { x: 0.44, y: 0.72 },
    rightKnee: { x: 0.56, y: 0.72 },
    leftAnkle: { x: 0.44, y: 0.91 },
    rightAnkle: { x: 0.56, y: 0.91 },
  };
}

export async function loadImage(src) {
  const img = new Image();
  img.decoding = "async";
  img.src = src;
  await img.decode();
  return img;
}

export async function fileToResizedBlob(file, maxSide = 1400) {
  const bitmap = await createImageBitmap(file);
  const scale = Math.min(1, maxSide / Math.max(bitmap.width, bitmap.height));
  const w = Math.max(1, Math.round(bitmap.width * scale));
  const h = Math.max(1, Math.round(bitmap.height * scale));
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(bitmap, 0, 0, w, h);
  bitmap.close();
  const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.9));
  return blob;
}

export function blobToUrl(blob) {
  return URL.createObjectURL(blob);
}

function colorDist(a, b) {
  const dr = a[0] - b[0];
  const dg = a[1] - b[1];
  const db = a[2] - b[2];
  return Math.sqrt(dr * dr + dg * dg + db * db);
}

function sampleCorners(data, w, h) {
  const pts = [
    [2, 2],
    [w - 3, 2],
    [2, h - 3],
    [w - 3, h - 3],
    [Math.floor(w / 2), 2],
    [Math.floor(w / 2), h - 3],
  ];
  return pts.map(([x, y]) => {
    const i = (y * w + x) * 4;
    return [data[i], data[i + 1], data[i + 2]];
  });
}

function hasUsefulAlpha(data) {
  let transparent = 0;
  for (let i = 3; i < data.length; i += 4) {
    if (data[i] < 16) transparent += 1;
  }
  return transparent > data.length / 4 / 20;
}

export function cutoutGarment(image, tolerance = 36) {
  const canvas = document.createElement("canvas");
  canvas.width = image.width;
  canvas.height = image.height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(image, 0, 0);
  const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
  const { data, width, height } = imageData;
  if (hasUsefulAlpha(data)) return cropOpaque(canvas);
  const original = new Uint8ClampedArray(data);
  const corners = sampleCorners(data, width, height);
  const bg = corners
    .reduce((acc, c) => [acc[0] + c[0], acc[1] + c[1], acc[2] + c[2]], [0, 0, 0])
    .map((v) => v / corners.length);

  const visited = new Uint8Array(width * height);
  const stack = [];
  const pushIfBg = (x, y) => {
    if (x < 0 || y < 0 || x >= width || y >= height) return;
    const idx = y * width + x;
    if (visited[idx]) return;
    const i = idx * 4;
    const color = [data[i], data[i + 1], data[i + 2]];
    if (colorDist(color, bg) <= tolerance) {
      visited[idx] = 1;
      stack.push(idx);
    }
  };

  for (let x = 0; x < width; x += 1) {
    pushIfBg(x, 0);
    pushIfBg(x, height - 1);
  }
  for (let y = 0; y < height; y += 1) {
    pushIfBg(0, y);
    pushIfBg(width - 1, y);
  }

  while (stack.length) {
    const idx = stack.pop();
    const x = idx % width;
    const y = Math.floor(idx / width);
    data[idx * 4 + 3] = 0;
    pushIfBg(x + 1, y);
    pushIfBg(x - 1, y);
    pushIfBg(x, y + 1);
    pushIfBg(x, y - 1);
  }

  let opaque = 0;
  let centerOpaque = 0;
  let centerTotal = 0;
  const centerLeft = Math.floor(width * 0.3);
  const centerRight = Math.ceil(width * 0.7);
  const centerTop = Math.floor(height * 0.28);
  const centerBottom = Math.ceil(height * 0.72);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const alpha = data[(y * width + x) * 4 + 3];
      if (alpha > 16) opaque += 1;
      if (x >= centerLeft && x < centerRight && y >= centerTop && y < centerBottom) {
        centerTotal += 1;
        if (alpha > 16) centerOpaque += 1;
      }
    }
  }
  if (opaque < width * height * 0.04 || centerOpaque < centerTotal * 0.28) {
    for (let i = 0; i < data.length; i += 1) data[i] = original[i];
  }

  ctx.putImageData(imageData, 0, 0);
  return cropOpaque(canvas);
}

function cropOpaque(canvas) {
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  const { data, width, height } = ctx.getImageData(0, 0, canvas.width, canvas.height);
  let minX = width;
  let minY = height;
  let maxX = 0;
  let maxY = 0;
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      if (data[(y * width + x) * 4 + 3] > 16) {
        if (x < minX) minX = x;
        if (y < minY) minY = y;
        if (x > maxX) maxX = x;
        if (y > maxY) maxY = y;
      }
    }
  }
  if (maxX <= minX || maxY <= minY) return canvas;
  const pad = 4;
  minX = Math.max(0, minX - pad);
  minY = Math.max(0, minY - pad);
  maxX = Math.min(width - 1, maxX + pad);
  maxY = Math.min(height - 1, maxY + pad);
  const out = document.createElement("canvas");
  out.width = maxX - minX + 1;
  out.height = maxY - minY + 1;
  out.getContext("2d").drawImage(canvas, minX, minY, out.width, out.height, 0, 0, out.width, out.height);
  return out;
}

export function extractPalette(image, count = 4) {
  const canvas = document.createElement("canvas");
  const size = 48;
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(image, 0, 0, size, size);
  const { data } = ctx.getImageData(0, 0, size, size);
  const pixels = [];
  for (let i = 0; i < data.length; i += 4) {
    if (data[i + 3] < 40) continue;
    pixels.push([data[i], data[i + 1], data[i + 2]]);
  }
  if (!pixels.length) return [{ r: 180, g: 180, b: 180, hex: "#b4b4b4", name: "灰色" }];

  const centers = [];
  const step = Math.max(1, Math.floor(pixels.length / count));
  for (let i = 0; i < count; i += 1) centers.push(pixels[Math.min(pixels.length - 1, i * step)].slice());

  let buckets = centers.map(() => []);
  for (let iter = 0; iter < 8; iter += 1) {
    buckets = centers.map(() => []);
    for (const p of pixels) {
      let best = 0;
      let bestDist = Infinity;
      centers.forEach((c, idx) => {
        const d = colorDist(p, c);
        if (d < bestDist) {
          bestDist = d;
          best = idx;
        }
      });
      buckets[best].push(p);
    }
    buckets.forEach((bucket, idx) => {
      if (!bucket.length) return;
      const sum = bucket.reduce((acc, p) => [acc[0] + p[0], acc[1] + p[1], acc[2] + p[2]], [0, 0, 0]);
      centers[idx] = sum.map((v) => Math.round(v / bucket.length));
    });
  }

  return centers
    .map((c, idx) => ({
      r: c[0],
      g: c[1],
      b: c[2],
      hex: rgbToHex(c),
      name: colorName(c),
      weight: buckets[idx].length,
    }))
    .sort((a, b) => b.weight - a.weight)
    .filter((c, idx, arr) => arr.findIndex((o) => colorDist([o.r, o.g, o.b], [c.r, c.g, c.b]) < 18) === idx);
}

export function sampleSkinTone(image, pose) {
  const canvas = document.createElement("canvas");
  canvas.width = image.width;
  canvas.height = image.height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(image, 0, 0);
  const x = Math.round((pose?.nose?.x ?? 0.5) * image.width);
  const y = Math.round(((pose?.nose?.y ?? 0.16) + 0.04) * image.height);
  const size = Math.max(8, Math.round(image.width * 0.04));
  const sx = Math.max(0, x - size);
  const sy = Math.max(0, y - size);
  const sw = Math.min(image.width - sx, size * 2);
  const sh = Math.min(image.height - sy, size * 2);
  const { data } = ctx.getImageData(sx, sy, sw, sh);
  let r = 0;
  let g = 0;
  let b = 0;
  let n = 0;
  for (let i = 0; i < data.length; i += 4) {
    r += data[i];
    g += data[i + 1];
    b += data[i + 2];
    n += 1;
  }
  const color = [Math.round(r / n), Math.round(g / n), Math.round(b / n)];
  const warm = color[0] - color[2] > 18;
  return {
    rgb: color,
    hex: rgbToHex(color),
    undertone: warm ? "warm" : "cool",
    label: warm ? "暖膚色" : "冷膚色",
  };
}

export function rgbToHex([r, g, b]) {
  return `#${[r, g, b].map((v) => v.toString(16).padStart(2, "0")).join("")}`;
}

export function colorName([r, g, b]) {
  const max = Math.max(r, g, b);
  const min = Math.min(r, g, b);
  const light = (max + min) / 2;
  if (max - min < 28) {
    if (light > 210) return "白色";
    if (light > 170) return "淺灰";
    if (light > 90) return "灰色";
    return "黑色";
  }
  if (r > g && g >= b && r - b > 18 && b < 140 && g > 35) {
    if (r > 190 && g > 100 && b < 70) return "橘色";
    if (light > 125 && r > 140) return "駝色";
    return "棕色";
  }
  if (r > g && r > b) return g > 110 ? "橘色" : light > 140 ? "粉色" : "紅色";
  if (g > r && g > b) return "綠色";
  if (b > r && b > g) return light > 150 ? "淺藍" : "藍色";
  if (r > 140 && b > 140) return "紫色";
  return "彩色";
}

export function colorDistance(a, b) {
  return colorDist([a.r, a.g, a.b], [b.r, b.g, b.b]);
}

async function ensurePoseLandmarker() {
  if (poseLandmarker || poseLoadError) return poseLandmarker;
  try {
    const vision = await import("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/+esm");
    const fileset = await vision.FilesetResolver.forVisionTasks(MEDIAPIPE_WASM);
    poseLandmarker = await vision.PoseLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: POSE_MODEL, delegate: "GPU" },
      runningMode: "IMAGE",
      numPoses: 1,
    });
  } catch (error) {
    try {
      const vision = await import("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/+esm");
      const fileset = await vision.FilesetResolver.forVisionTasks(MEDIAPIPE_WASM);
      poseLandmarker = await vision.PoseLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: POSE_MODEL, delegate: "CPU" },
        runningMode: "IMAGE",
        numPoses: 1,
      });
    } catch (inner) {
      poseLoadError = inner;
      poseLandmarker = null;
    }
  }
  return poseLandmarker;
}

function landmarkPoint(landmarks, index) {
  const p = landmarks[index];
  if (!p || (p.visibility != null && p.visibility < 0.35)) return null;
  return { x: p.x, y: p.y };
}

export async function detectPose(image) {
  const landmarker = await ensurePoseLandmarker();
  if (!landmarker) return fallbackPose();
  try {
    const result = landmarker.detect(image);
    const landmarks = result?.landmarks?.[0];
    if (!landmarks) return fallbackPose();
    const pose = {
      source: "mediapipe",
      nose: landmarkPoint(landmarks, 0),
      leftShoulder: landmarkPoint(landmarks, 11),
      rightShoulder: landmarkPoint(landmarks, 12),
      leftHip: landmarkPoint(landmarks, 23),
      rightHip: landmarkPoint(landmarks, 24),
      leftKnee: landmarkPoint(landmarks, 25),
      rightKnee: landmarkPoint(landmarks, 26),
      leftAnkle: landmarkPoint(landmarks, 27),
      rightAnkle: landmarkPoint(landmarks, 28),
    };
    if (!pose.leftShoulder || !pose.rightShoulder || !pose.leftHip || !pose.rightHip) {
      return fallbackPose();
    }
    const fallback = fallbackPose();
    for (const key of Object.keys(fallback)) {
      if (key === "source") continue;
      if (!pose[key]) pose[key] = fallback[key];
    }
    return pose;
  } catch (error) {
    return fallbackPose();
  }
}

export function fitLayer(category, pose, imageAspect) {
  const mid = (a, b) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 });
  const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
  const shoulders = mid(pose.leftShoulder, pose.rightShoulder);
  const hips = mid(pose.leftHip, pose.rightHip);
  const ankles = mid(pose.leftAnkle, pose.rightAnkle);
  const shoulderW = Math.max(0.14, dist(pose.leftShoulder, pose.rightShoulder));
  const hipW = Math.max(0.1, dist(pose.leftHip, pose.rightHip));
  const aspect = Math.max(0.35, imageAspect || 1);

  let x = shoulders.x;
  let targetW = shoulderW * 1.9;
  let targetTop = shoulders.y - 0.02;
  let maxH = Math.max(0.18, (hips.y - shoulders.y) * 1.28);

  if (category === "top") {
    targetW = shoulderW * 2.2;
    targetTop = shoulders.y - 0.018;
    maxH = Math.max(0.2, (hips.y - shoulders.y) * 1.32);
  } else if (category === "outer") {
    targetW = shoulderW * 2.15;
    targetTop = shoulders.y - 0.03;
    maxH = Math.max(0.26, (hips.y - shoulders.y) * 1.85);
  } else if (category === "dress") {
    targetW = shoulderW * 2.05;
    targetTop = shoulders.y - 0.02;
    maxH = Math.max(0.36, ankles.y - shoulders.y - 0.04);
  } else if (category === "bottom") {
    x = hips.x;
    targetW = Math.max(hipW * 1.85, shoulderW * 1.2);
    targetTop = hips.y - 0.015;
    maxH = Math.max(0.24, ankles.y - hips.y + 0.02);
  } else if (category === "shoes") {
    x = ankles.x;
    targetW = Math.max(hipW * 1.7, shoulderW * 0.95);
    maxH = 0.075;
    targetTop = ankles.y - maxH * 0.35;
  } else if (category === "accessory") {
    targetW = shoulderW * 0.72;
    targetTop = shoulders.y - 0.01;
    maxH = Math.max(0.16, (hips.y - shoulders.y) * 0.95);
  }

  let width = targetW;
  let height = width / aspect;
  if (category === "bottom" || category === "dress") {
    height = maxH;
    width = height * aspect;
    if (width < targetW) {
      width = targetW;
      height = width / aspect;
    }
  } else if (height > maxH) {
    height = maxH;
    width = height * aspect;
  }

  return {
    x,
    y: targetTop + height / 2,
    width,
    height,
    scale: 1,
    rotation: 0,
  };
}
