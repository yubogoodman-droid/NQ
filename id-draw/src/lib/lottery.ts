import { randomInt } from "node:crypto";
import { sql, withTransaction, type Queryable } from "./db";
import { MAX_PARTICIPANTS, MAX_PRIZES } from "./limits";

export type Participant = { id: number; code: string };
export type Prize = { id: number; name: string; quantity: number; remaining: number };
export type DrawRow = {
  id: number;
  code: string;
  prize_id: number;
  prize_name: string;
  drawn_at: string;
};

export type LotteryState = {
  participants: Participant[];
  prizes: Prize[];
  draws: DrawRow[];
  remainingIds: number;
  remainingPrizes: number;
};

function pickIndex(length: number): number {
  return randomInt(length);
}

export async function getState(): Promise<LotteryState> {
  const participants = await sql<Participant>(
    "select id, code from participants order by id asc",
  );
  const prizes = await sql<Prize>(
    `select p.id, p.name, p.quantity,
            (p.quantity - coalesce(count(d.id), 0))::int as remaining
     from prizes p
     left join draws d on d.prize_id = p.id
     group by p.id
     order by p.id asc`,
  );
  const draws = await sql<DrawRow>(
    `select d.id, pt.code, d.prize_id, pz.name as prize_name, d.drawn_at
     from draws d
     join participants pt on pt.id = d.participant_id
     join prizes pz on pz.id = d.prize_id
     order by d.id desc`,
  );
  const drawnIds = new Set(
    (
      await sql<{ participant_id: number }>("select participant_id from draws")
    ).map((r) => r.participant_id),
  );
  return {
    participants,
    prizes,
    draws,
    remainingIds: participants.filter((p) => !drawnIds.has(p.id)).length,
    remainingPrizes: prizes.reduce((sum, p) => sum + Math.max(0, p.remaining), 0),
  };
}

export async function addParticipants(codes: string[]): Promise<{ added: number; skipped: number }> {
  const existing = await sql<{ n: string }>("select count(*)::text as n from participants");
  const count = Number(existing[0]?.n ?? 0);
  if (count >= MAX_PARTICIPANTS) {
    throw new Error(`參加者最多 ${MAX_PARTICIPANTS} 人`);
  }
  const room = MAX_PARTICIPANTS - count;
  const toAdd = codes.slice(0, room);
  let added = 0;
  for (const code of toAdd) {
    const rows = await sql<{ id: number }>(
      "insert into participants (code) values ($1) on conflict (code) do nothing returning id",
      [code],
    );
    if (rows.length) added += 1;
  }
  return { added, skipped: codes.length - added };
}

export async function removeParticipant(id: number): Promise<void> {
  const drawn = await sql("select 1 from draws where participant_id = $1", [id]);
  if (drawn.length) throw new Error("已中獎的 ID 不能刪除，請先重置開獎紀錄");
  const rows = await sql("delete from participants where id = $1 returning id", [id]);
  if (!rows.length) throw new Error("找不到這個 ID");
}

export async function addPrize(name: string, quantity: number): Promise<void> {
  const existing = await sql<{ n: string }>("select count(*)::text as n from prizes");
  if (Number(existing[0]?.n ?? 0) >= MAX_PRIZES) {
    throw new Error(`獎項最多 ${MAX_PRIZES} 種`);
  }
  await sql("insert into prizes (name, quantity) values ($1, $2)", [name, quantity]);
}

export async function removePrize(id: number): Promise<void> {
  const drawn = await sql("select 1 from draws where prize_id = $1", [id]);
  if (drawn.length) throw new Error("已抽出的獎項不能刪除，請先重置開獎紀錄");
  const rows = await sql("delete from prizes where id = $1 returning id", [id]);
  if (!rows.length) throw new Error("找不到這個獎項");
}

async function lockBoard(tx: Queryable) {
  await tx.query("select pg_advisory_xact_lock(8811001)");
}

async function drawOnceTx(tx: Queryable, prizeId: number | null): Promise<DrawRow> {
  const remainingIds = await tx.query<{ id: number; code: string }>(
    `select p.id, p.code
     from participants p
     where not exists (select 1 from draws d where d.participant_id = p.id)
     order by p.id
     for update`,
  );
  if (!remainingIds.length) throw new Error("沒有尚未中獎的 ID 了");

  const remainingPrizes = await tx.query<{ id: number; name: string; remaining: number }>(
    `select p.id, p.name,
            (p.quantity - coalesce((select count(*) from draws d where d.prize_id = p.id), 0))::int as remaining
     from prizes p
     where ($1::int is null or p.id = $1)
     order by p.id
     for update`,
    [prizeId],
  );
  const pool = remainingPrizes.filter((p) => p.remaining > 0);
  if (!pool.length) {
    throw new Error(prizeId ? "這個獎項已經抽完了" : "獎項都抽完了");
  }

  const winner = remainingIds[pickIndex(remainingIds.length)];
  const prize = prizeId ? pool[0] : pool[pickIndex(pool.length)];
  const inserted = await tx.query<DrawRow>(
    `insert into draws (participant_id, prize_id)
     values ($1, $2)
     returning id, $3::text as code, prize_id, $4::text as prize_name, drawn_at`,
    [winner.id, prize.id, winner.code, prize.name],
  );
  return inserted[0];
}

export async function drawOne(prizeId: number | null): Promise<DrawRow> {
  return withTransaction(async (tx) => {
    await lockBoard(tx);
    return drawOnceTx(tx, prizeId);
  });
}

export async function drawAll(): Promise<DrawRow[]> {
  return withTransaction(async (tx) => {
    await lockBoard(tx);
    const results: DrawRow[] = [];
    for (let i = 0; i < 2000; i++) {
      try {
        results.push(await drawOnceTx(tx, null));
      } catch (error) {
        const message = error instanceof Error ? error.message : "";
        if (message.includes("沒有尚未中獎") || message.includes("獎項都抽完")) break;
        throw error;
      }
    }
    if (!results.length) throw new Error("目前沒有可抽出的組合，請確認 ID 與獎項");
    return results;
  });
}

export async function resetDraws(): Promise<void> {
  await sql("delete from draws");
}

export async function resetAll(): Promise<void> {
  await withTransaction(async (tx) => {
    await lockBoard(tx);
    await tx.query("delete from draws");
    await tx.query("delete from prizes");
    await tx.query("delete from participants");
  });
}

export async function lookup(code: string): Promise<{
  code: string;
  found: boolean;
  won: boolean;
  prizeName: string | null;
  drawnAt: string | null;
}> {
  const rows = await sql<{ code: string; prize_name: string | null; drawn_at: string | null }>(
    `select p.code, pz.name as prize_name, d.drawn_at
     from participants p
     left join draws d on d.participant_id = p.id
     left join prizes pz on pz.id = d.prize_id
     where p.code = $1`,
    [code],
  );
  if (!rows.length) {
    return { code, found: false, won: false, prizeName: null, drawnAt: null };
  }
  return {
    code: rows[0].code,
    found: true,
    won: Boolean(rows[0].prize_name),
    prizeName: rows[0].prize_name,
    drawnAt: rows[0].drawn_at,
  };
}
