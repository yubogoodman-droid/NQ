import { requireOwner } from "@/lib/auth";
import { addPrize, getState, removePrize } from "@/lib/lottery";
import {
  allowWrite,
  jsonError,
  jsonOk,
  normalizePrizeName,
  normalizeQuantity,
} from "@/lib/limits";

export const dynamic = "force-dynamic";

export async function POST(request: Request) {
  const owner = await requireOwner(request);
  if (owner instanceof Response) return owner;
  if (!allowWrite(owner.sub)) return jsonError("操作太頻繁，請稍後再試", 429);
  try {
    const body = (await request.json().catch(() => null)) as
      | { name?: unknown; quantity?: unknown }
      | null;
    const name = normalizePrizeName(body?.name);
    const quantity = normalizeQuantity(body?.quantity ?? 1);
    if (!name) return jsonError("請填寫獎項名稱", 400);
    if (!quantity) return jsonError("數量需為 1 到 500 的整數", 400);
    await addPrize(name, quantity);
    return jsonOk({ state: await getState() });
  } catch (error) {
    const message = error instanceof Error ? error.message : "加入獎項失敗";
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
    if (!Number.isInteger(id) || id < 1) return jsonError("缺少要刪除的獎項", 400);
    await removePrize(id);
    return jsonOk({ state: await getState() });
  } catch (error) {
    const message = error instanceof Error ? error.message : "刪除失敗";
    return jsonError(message, 400);
  }
}
