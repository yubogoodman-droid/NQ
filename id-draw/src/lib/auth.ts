import { requireIdentity } from "../../cursor/identity";
import { jsonError } from "./limits";

const OWNER_USER_ID = 384402697;

type Viewer = {
  kind: string;
  sub: string;
  userId?: number;
  ownerUserId?: number;
};

function published(): boolean {
  return (process.env.CURSOR_APP_ID?.trim() ?? "") !== "";
}

export function isOwner(viewer: Viewer): boolean {
  if (!published()) return true;
  if (viewer.kind === "person") return viewer.userId === OWNER_USER_ID;
  if (viewer.kind === "key") return viewer.ownerUserId === OWNER_USER_ID;
  return false;
}

export async function requireViewer(request: Request): Promise<Viewer | Response> {
  const identity = await requireIdentity(request);
  if (identity instanceof Response) return identity;
  return identity;
}

export async function requireOwner(request: Request): Promise<Viewer | Response> {
  const viewer = await requireViewer(request);
  if (viewer instanceof Response) return viewer;
  if (!isOwner(viewer)) {
    return jsonError("只有主辦人可以操作抽獎", 403);
  }
  return viewer;
}
