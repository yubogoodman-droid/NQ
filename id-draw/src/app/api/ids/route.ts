import { requireOwner } from "@/lib/auth";
import { addParticipants, getState, removeParticipant } from "@/lib/lottery";
import { allowWrite, jsonError, jsonOk, parseCodes } from "@/lib/limits";

export const dynamic = "force-dynamic";

export async function POST(request: Request) {
  const owner = await requireOwner(request);
  if (owner instanceof Response) return owner;
  if (!allowWrite(owner.sub)) return jsonError("操作太頻繁，請稍後再試", 429);
  try {
    const body = (await request.json().catch(() => null)) as { codes?: unknown } | null;
    const codes = parseCodes(body?.codes);
    if (!codes.length) return jsonError("請填入至少一個 ID", 400);
    if (codes.length > 500) return jsonError("一次最多加入 500 個 ID", 400);
    const result = await addParticipants(codes);
    return jsonOk({ ...result, state: await getState() });
  } catch (error) {
    const message = error instanceof Error ? error.message : "加入 ID 失敗";
    return jsonError(message, 400);
  }
}

export async function DELETE(request: Request) {
  const owner = await requireOwner(request);
  if (owner instanceof Response) return owner;
  if (!allowWrite(owner.sub)) return jsonError("操作太頻繁，請稍後再試", 429);
  try {
    const body = (await request.json().catch(() => null)) as { id?: unknown } | null;
    const id = typeof body?.id === "number" ? body.id : Number(body?.id);
    if (!Number.isInteger(id) || id < 1) return jsonError("缺少要刪除的 ID", 400);
    await removeParticipant(id);
    return jsonOk({ state: await getState() });
  } catch (error) {
    const message = error instanceof Error ? error.message : "刪除失敗";
    return jsonError(message, 400);
  }
}
