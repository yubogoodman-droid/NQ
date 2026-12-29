import { colorDistance, OCCASION_LABELS } from "./vision.js";

const NEUTRALS = new Set(["白色", "黑色", "灰色", "淺灰", "駝色", "棕色"]);

function mainColor(item) {
  return item.palette?.[0] || { r: 160, g: 160, b: 160, name: "灰色" };
}

function isNeutral(color) {
  return NEUTRALS.has(color.name);
}

function harmonyScore(a, b) {
  const dist = colorDistance(a, b);
  if (isNeutral(a) || isNeutral(b)) return 18;
  if (dist < 28) return 8;
  if (dist < 70) return 14;
  if (dist > 140) return 16;
  return 10;
}

function undertoneScore(color, skin) {
  if (!skin) return 6;
  if (isNeutral(color)) return 8;
  if (skin.undertone === "warm") {
    if (["駝色", "棕色", "橘色", "紅色", "綠色"].includes(color.name)) return 12;
    if (["藍色", "紫色"].includes(color.name)) return 6;
  } else {
    if (["藍色", "紫色", "粉色", "白色", "黑色"].includes(color.name)) return 12;
    if (["橘色", "駝色"].includes(color.name)) return 7;
  }
  return 8;
}

function occasionScore(item, occasion) {
  if (!occasion) return 6;
  if (item.occasion === occasion) return 14;
  if (item.occasion === "daily") return 8;
  return 3;
}

function seasonScore(item, season) {
  if (!season || season === "all" || item.season === "all") return 8;
  return item.season === season ? 12 : 3;
}

function contrastScore(top, bottom) {
  const dist = colorDistance(mainColor(top), mainColor(bottom));
  if (dist > 80) return 12;
  if (dist > 40) return 8;
  return 4;
}

function describeOutfit(pieces, occasion, skin) {
  const names = pieces.map((p) => p.name);
  const colors = pieces.map((p) => `${p.name}是${mainColor(p).name}`);
  const reasons = [];
  reasons.push(`${colors.join("，")}。`);
  if (skin) {
    const lead = mainColor(pieces[0]);
    if (skin.undertone === "warm" && ["駝色", "棕色", "紅色", "綠色", "橘色"].includes(lead.name)) {
      reasons.push(`${skin.label}配${lead.name}會比較有精神。`);
    } else if (skin.undertone === "cool" && ["藍色", "白色", "黑色", "粉色", "紫色"].includes(lead.name)) {
      reasons.push(`${skin.label}配${lead.name}會比較乾淨。`);
    } else {
      reasons.push(`你目前是${skin.label}，這套用中性色或對比色來平衡。`);
    }
  }
  if (occasion) {
    const matched = pieces.filter((p) => p.occasion === occasion).map((p) => p.name);
    if (matched.length) {
      reasons.push(`${matched.join("、")}本身就適合${OCCASION_LABELS[occasion]}。`);
    } else {
      reasons.push(`這套偏日常，穿去${OCCASION_LABELS[occasion]}也可以，但正式感普通。`);
    }
  }
  const top = pieces.find((p) => p.category === "top" || p.category === "dress");
  const bottom = pieces.find((p) => p.category === "bottom");
  if (top && bottom) {
    const dist = colorDistance(mainColor(top), mainColor(bottom));
    reasons.push(
      dist > 70
        ? `${top.name}和${bottom.name}對比清楚，比較有造型感。`
        : `${top.name}和${bottom.name}顏色接近，看起來比較溫和。`,
    );
  }
  if (pieces.some((p) => p.category === "outer")) {
    const outer = pieces.find((p) => p.category === "outer");
    reasons.push(`外面加${outer.name}，出門比較完整。`);
  }
  return {
    title: names.join(" ＋ "),
    reasons,
  };
}

function scorePieces(pieces, occasion, season, skin) {
  let score = 18;
  for (const item of pieces) {
    score += occasionScore(item, occasion) * 0.7;
    score += seasonScore(item, season) * 0.55;
    score += undertoneScore(mainColor(item), skin) * 0.45;
  }
  for (let i = 0; i < pieces.length; i += 1) {
    for (let j = i + 1; j < pieces.length; j += 1) {
      score += harmonyScore(mainColor(pieces[i]), mainColor(pieces[j])) * 0.35;
    }
  }
  const top = pieces.find((p) => p.category === "top" || p.category === "dress");
  const bottom = pieces.find((p) => p.category === "bottom");
  if (top && bottom) score += contrastScore(top, bottom) * 0.6;
  if (pieces.some((p) => p.category === "shoes")) score += 4;
  const mismatched = pieces.filter((p) => occasion && p.occasion !== occasion && p.occasion !== "daily").length;
  score -= mismatched * 4;
  return Math.max(62, Math.min(95, Math.round(46 + score * 0.32)));
}

function pickBest(items, category, occasion, season) {
  return items
    .filter((item) => item.category === category)
    .sort((a, b) => {
      const sa = occasionScore(a, occasion) + seasonScore(a, season);
      const sb = occasionScore(b, occasion) + seasonScore(b, season);
      return sb - sa;
    });
}

export function recommendOutfits(garments, { occasion = "daily", season = "all", skin = null } = {}) {
  const tops = pickBest(garments, "top", occasion, season);
  const bottoms = pickBest(garments, "bottom", occasion, season);
  const dresses = pickBest(garments, "dress", occasion, season);
  const outers = pickBest(garments, "outer", occasion, season);
  const shoes = pickBest(garments, "shoes", occasion, season);
  const accessories = pickBest(garments, "accessory", occasion, season);

  const combos = [];

  for (const top of tops.slice(0, 4)) {
    for (const bottom of bottoms.slice(0, 4)) {
      const pieces = [top, bottom];
      if (shoes[0]) pieces.push(shoes[0]);
      if (season === "cold" && outers[0]) pieces.push(outers[0]);
      if (occasion === "date" && accessories[0]) pieces.push(accessories[0]);
      combos.push(pieces);
      if (outers[0] && season !== "cold" && occasion !== "daily" && occasion !== "sport") {
        combos.push([...pieces, outers[0]]);
      }
    }
  }

  for (const dress of dresses.slice(0, 3)) {
    const pieces = [dress];
    if (shoes[0]) pieces.push(shoes[0]);
    if (outers[0] && (season === "cold" || occasion === "work" || occasion === "formal")) {
      pieces.push(outers[0]);
    }
    if (accessories[0]) pieces.push(accessories[0]);
    combos.push(pieces);
  }

  const ranked = combos
    .map((pieces) => {
      const score = scorePieces(pieces, occasion, season, skin);
      const copy = describeOutfit(pieces, occasion, skin);
      return {
        id: pieces.map((p) => p.id).join("-"),
        score,
        pieces,
        title: copy.title,
        reasons: copy.reasons,
      };
    })
    .sort((a, b) => b.score - a.score);

  const unique = [];
  const seen = new Set();
  for (const item of ranked) {
    if (seen.has(item.id)) continue;
    seen.add(item.id);
    unique.push(item);
    if (unique.length >= 5) break;
  }
  return unique;
}
