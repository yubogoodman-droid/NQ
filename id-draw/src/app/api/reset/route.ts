import { requireOwner } from "@/lib/auth";
import { getState, resetAll, resetDraws } from "@/lib/lottery";
import { allowWrite, jsonError, jsonOk } from "@/lib/limits";

export const dynamic = "force-dynamic";

export async function POST(request: Request) {
  const owner = await requireOwner(request);
  if (owner instanceof Response) return owner;
  if (!allowWrite(owner.sub)) return jsonError("操作太頻繁，請稍後再試", 429);
  try {
    const body = (await request.json().catch(() => ({}))) as { scope?: unknown };
    if (body.scope === "all") await resetAll();
    else await resetDraws();
    return jsonOk({ state: await getState() });
  } catch (error) {
    console.error("reset failed", error instanceof Error ? error.message : "unknown");
    return jsonError("重置失敗", 500);
  }
}
