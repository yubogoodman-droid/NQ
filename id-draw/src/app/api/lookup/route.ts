import { lookup } from "@/lib/lottery";
import { jsonError, jsonOk, normalizeCode } from "@/lib/limits";

export const dynamic = "force-dynamic";

export async function GET(request: Request) {
  try {
    const url = new URL(request.url);
    const code = normalizeCode(url.searchParams.get("code"));
    if (!code) return jsonError("請輸入要查詢的 ID", 400);
    return jsonOk(await lookup(code));
  } catch (error) {
    console.error("lookup failed", error instanceof Error ? error.message : "unknown");
    return jsonError("查詢失敗", 500);
  }
}
