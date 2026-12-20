const WINDOW_MS = 60_000;
const MAX_WRITES = 80;
const hits = new Map<string, number[]>();

export function clientKey(request: Request): string {
  const forwarded = request.headers.get("x-forwarded-for")?.split(",")[0]?.trim();
  return forwarded || request.headers.get("x-real-ip") || "local";
}

export function allowWrite(request: Request): boolean {
  const key = clientKey(request);
  const now = Date.now();
  const recent = (hits.get(key) ?? []).filter((t) => now - t < WINDOW_MS);
  if (recent.length >= MAX_WRITES) {
    hits.set(key, recent);
    return false;
  }
  recent.push(now);
  hits.set(key, recent);
  if (hits.size > 2000) {
    for (const [k, times] of hits) {
      if (times.every((t) => now - t >= WINDOW_MS)) hits.delete(k);
    }
  }
  return true;
}

export const MAX_PARTICIPANTS = 2000;
export const MAX_PRIZES = 80;
export const MAX_CODE_LEN = 64;
export const MAX_PRIZE_NAME_LEN = 80;
export const MAX_PRIZE_QTY = 500;

export function normalizeCode(raw: unknown): string | null {
  if (typeof raw !== "string") return null;
  const code = raw.trim().replace(/\s+/g, " ");
  if (!code || code.length > MAX_CODE_LEN) return null;
  if (/[\u0000-\u001f]/.test(code)) return null;
  return code;
}

export function parseCodes(raw: unknown): string[] {
  const text = typeof raw === "string" ? raw : Array.isArray(raw) ? raw.join("\n") : "";
  const seen = new Set<string>();
  const codes: string[] = [];
  for (const part of text.split(/[\n,，;；\t]+/)) {
    const code = normalizeCode(part);
    if (!code || seen.has(code)) continue;
    seen.add(code);
    codes.push(code);
  }
  return codes;
}

export function normalizePrizeName(raw: unknown): string | null {
  if (typeof raw !== "string") return null;
  const name = raw.trim().replace(/\s+/g, " ");
  if (!name || name.length > MAX_PRIZE_NAME_LEN) return null;
  if (/[\u0000-\u001f]/.test(name)) return null;
  return name;
}

export function normalizeQuantity(raw: unknown): number | null {
  const n = typeof raw === "number" ? raw : typeof raw === "string" ? Number(raw) : NaN;
  if (!Number.isInteger(n) || n < 1 || n > MAX_PRIZE_QTY) return null;
  return n;
}

export function jsonError(message: string, status: number) {
  return Response.json({ error: message }, { status, headers: { "cache-control": "no-store" } });
}

export function jsonOk(data: unknown, status = 200) {
  return Response.json(data, { status, headers: { "cache-control": "no-store" } });
}
