import { getState } from "@/lib/lottery";
import { jsonError, jsonOk } from "@/lib/limits";

export const dynamic = "force-dynamic";

export async function GET() {
  try {
    return jsonOk(await getState());
  } catch (error) {
    console.error("state failed", error instanceof Error ? error.message : "unknown");
    return jsonError("讀取抽獎資料失敗", 500);
  }
}
