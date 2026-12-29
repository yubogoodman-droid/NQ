import { requireOwner } from "@/lib/auth";
import { drawAll, drawOne, getState } from "@/lib/lottery";
import { allowWrite, jsonError, jsonOk } from "@/lib/limits";

export const dynamic = "force-dynamic";

export async function POST(request: Request) {
  const owner = await requireOwner(request);
  if (owner instanceof Response) return owner;
  if (!allowWrite(owner.sub)) return jsonError("操作太頻繁，請稍後再試", 429);
  try {
    const body = (await request.json().catch(() => ({}))) as {
      prizeId?: unknown;
      all?: unknown;
    };
    if (body.all === true) {
      const results = await drawAll();
      return jsonOk({ results, state: await getState() });
    }
    let prizeId: number | null = null;
    if (body.prizeId !== undefined && body.prizeId !== null && body.prizeId !== "") {
      prizeId = typeof body.prizeId === "number" ? body.prizeId : Number(body.prizeId);
      if (!Number.isInteger(prizeId) || prizeId < 1) return jsonError("獎項不正確", 400);
    }
    const result = await drawOne(prizeId);
    return jsonOk({ result, state: await getState() });
  } catch (error) {
    const message = error instanceof Error ? error.message : "抽獎失敗";
    return jsonError(message, 400);
  }
}
