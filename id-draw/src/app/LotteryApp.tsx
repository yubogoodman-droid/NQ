"use client";

import { FormEvent, useCallback, useEffect, useMemo, useState } from "react";
import { GiftMushroom, MapleLeaf, MiniTree, Snow } from "./Decor";

type Participant = { id: number; code: string };
type Prize = { id: number; name: string; quantity: number; remaining: number };
type DrawRow = {
  id: number;
  code: string;
  prize_id: number;
  prize_name: string;
  drawn_at: string;
};
type LotteryState = {
  participants: Participant[];
  prizes: Prize[];
  draws: DrawRow[];
  remainingIds: number;
  remainingPrizes: number;
};

const emptyState: LotteryState = {
  participants: [],
  prizes: [],
  draws: [],
  remainingIds: 0,
  remainingPrizes: 0,
};

async function readJson(res: Response) {
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || "操作失敗");
  return data;
}

export default function LotteryApp() {
  const [state, setState] = useState<LotteryState>(emptyState);
  const [idText, setIdText] = useState("");
  const [prizeName, setPrizeName] = useState("");
  const [prizeQty, setPrizeQty] = useState("1");
  const [prizePick, setPrizePick] = useState("");
  const [lookupCode, setLookupCode] = useState("");
  const [lookupMsg, setLookupMsg] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [rolling, setRolling] = useState(false);
  const [reelId, setReelId] = useState("準備開獎");
  const [reelPrize, setReelPrize] = useState("把 ID 和禮物放進聖誕袋後即可抽出");
  const [popup, setPopup] = useState<DrawRow | null>(null);

  const load = useCallback(async () => {
    const data = (await readJson(await fetch("/api/state", { cache: "no-store" }))) as LotteryState;
    setState(data);
  }, []);

  useEffect(() => {
    load().catch((err: unknown) => setError(err instanceof Error ? err.message : "讀取失敗"));
    const timer = setInterval(() => {
      load().catch(() => undefined);
    }, 4000);
    return () => clearInterval(timer);
  }, [load]);

  const drawnCodes = useMemo(() => new Set(state.draws.map((d) => d.code)), [state.draws]);
  const openPrizes = state.prizes.filter((p) => p.remaining > 0);

  async function run(task: () => Promise<void>) {
    setBusy(true);
    setError("");
    try {
      await task();
    } catch (err) {
      setError(err instanceof Error ? err.message : "操作失敗");
    } finally {
      setBusy(false);
    }
  }

  async function addIds(event: FormEvent) {
    event.preventDefault();
    await run(async () => {
      const data = await readJson(
        await fetch("/api/ids", {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({ codes: idText }),
        }),
      );
      setState(data.state);
      setIdText("");
    });
  }

  async function addPrize(event: FormEvent) {
    event.preventDefault();
    await run(async () => {
      const data = await readJson(
        await fetch("/api/prizes", {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({ name: prizeName, quantity: Number(prizeQty) }),
        }),
      );
      setState(data.state);
      setPrizeName("");
      setPrizeQty("1");
    });
  }

  async function removeId(id: number) {
    await run(async () => {
      const data = await readJson(
        await fetch("/api/ids", {
          method: "DELETE",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({ id }),
        }),
      );
      setState(data.state);
    });
  }

  async function removePrize(id: number) {
    await run(async () => {
      const data = await readJson(
        await fetch("/api/prizes", {
          method: "DELETE",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({ id }),
        }),
      );
      setState(data.state);
    });
  }

  async function animateTo(result: DrawRow) {
    const pool = state.participants.map((p) => p.code);
    setRolling(true);
    const started = Date.now();
    while (Date.now() - started < 1600) {
      const next = pool[Math.floor(Math.random() * pool.length)] || result.code;
      setReelId(next);
      setReelPrize("抽出中…");
      await new Promise((r) => setTimeout(r, 70));
    }
    setReelId(result.code);
    setReelPrize(result.prize_name);
    setRolling(false);
    setPopup(result);
  }

  async function draw(all = false) {
    await run(async () => {
      const data = await readJson(
        await fetch("/api/draw", {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify(all ? { all: true } : { prizeId: prizePick || null }),
        }),
      );
      if (all) {
        const last = data.results[data.results.length - 1] as DrawRow;
        setReelId(last.code);
        setReelPrize(`一次抽出 ${data.results.length} 筆`);
        setState(data.state);
        return;
      }
      await animateTo(data.result as DrawRow);
      setState(data.state);
    });
  }

  async function reset(scope: "draws" | "all") {
    const ok = confirm(
      scope === "all"
        ? "確定清空全部 ID、獎項與開獎紀錄？"
        : "確定只清除開獎紀錄，保留 ID 與獎項？",
    );
    if (!ok) return;
    await run(async () => {
      const data = await readJson(
        await fetch("/api/reset", {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({ scope }),
        }),
      );
      setState(data.state);
      setReelId("準備開獎");
      setReelPrize("把 ID 和禮物放進聖誕袋後即可抽出");
    });
  }

  async function lookup(event: FormEvent) {
    event.preventDefault();
    await run(async () => {
      const data = await readJson(
        await fetch(`/api/lookup?code=${encodeURIComponent(lookupCode.trim())}`, { cache: "no-store" }),
      );
      if (!data.found) setLookupMsg(`找不到 ID「${data.code}」`);
      else if (!data.won) setLookupMsg(`ID「${data.code}」尚未中獎`);
      else setLookupMsg(`ID「${data.code}」抽中：${data.prizeName}`);
    });
  }

  return (
    <>
      <Snow />
      <div className="hills" aria-hidden="true" />
      <div className="wrap">
      <header className="hero">
        <div className="hero-art">
          <MiniTree />
          <GiftMushroom />
          <MapleLeaf size={48} />
          <MiniTree />
        </div>
        <p className="eyebrow">MERRY MAPLE CHRISTMAS</p>
        <h1>聖誕楓葉抽獎</h1>
        <p className="lead">填入參加者 ID 與獎項，抽出今晚的幸運冒險家。知道網址的人都能一起查看與操作。</p>
      </header>

      <div className="stats">
        <div className="stat"><b>{state.participants.length}</b><span>參加 ID</span></div>
        <div className="stat"><b>{state.remainingIds}</b><span>尚未中獎</span></div>
        <div className="stat"><b>{state.remainingPrizes}</b><span>剩餘獎項</span></div>
        <div className="stat"><b>{state.draws.length}</b><span>已抽出</span></div>
      </div>

      <div className="grid">
        <section className="card">
          <h2>1. 填入參加者 ID</h2>
          <form onSubmit={addIds}>
            <label htmlFor="ids">一行一個，或用逗號分隔</label>
            <textarea
              id="ids"
              value={idText}
              onChange={(e) => setIdText(e.target.value)}
              placeholder={"例如：\nA001\nA002\nA003"}
            />
            <div className="row">
              <button className="btn" disabled={busy} type="submit">加入 ID</button>
            </div>
          </form>
          <p className="hint">重複的 ID 會自動略過。已中獎的 ID 需先重置開獎紀錄才能刪除。</p>
          <div className="chips">
            {state.participants.length === 0 && <span className="muted">尚未加入 ID</span>}
            {state.participants.map((p) => (
              <span className="chip" key={p.id}>
                {p.code}
                {drawnCodes.has(p.code) ? " · 已中獎" : ""}
                {!drawnCodes.has(p.code) && (
                  <button type="button" onClick={() => removeId(p.id)} aria-label={`刪除 ${p.code}`}>×</button>
                )}
              </span>
            ))}
          </div>
        </section>

        <section className="card">
          <h2>2. 填入獎項</h2>
          <form onSubmit={addPrize}>
            <label htmlFor="prize-name">獎項名稱</label>
            <input
              id="prize-name"
              value={prizeName}
              onChange={(e) => setPrizeName(e.target.value)}
              placeholder="例如：藍牙耳機"
            />
            <div className="row">
              <div>
                <label htmlFor="prize-qty">數量</label>
                <input
                  id="prize-qty"
                  inputMode="numeric"
                  value={prizeQty}
                  onChange={(e) => setPrizeQty(e.target.value)}
                />
              </div>
              <div style={{ display: "flex", alignItems: "end" }}>
                <button className="btn" disabled={busy} type="submit" style={{ width: "100%" }}>加入獎項</button>
              </div>
            </div>
          </form>
          <ul className="prize-list">
            {state.prizes.length === 0 && <li className="muted">尚未加入獎項</li>}
            {state.prizes.map((p) => (
              <li key={p.id}>
                <span>
                  {p.name}
                  <span className="muted"> · 剩 {p.remaining} / {p.quantity}</span>
                </span>
                {p.remaining === p.quantity && (
                  <button className="btn ghost" type="button" onClick={() => removePrize(p.id)}>刪除</button>
                )}
              </li>
            ))}
          </ul>
        </section>

        <section className="card full">
          <h2>3. 聖誕開獎</h2>
          <div className="stage">
            <div className="reel">
              <div>
                <div className="id">{reelId}</div>
                <div className="prize-name">{reelPrize}</div>
              </div>
            </div>
            <label htmlFor="prize-pick">指定獎項（可不選，改為隨機抽剩餘獎）</label>
            <select id="prize-pick" value={prizePick} onChange={(e) => setPrizePick(e.target.value)}>
              <option value="">隨機抽剩餘獎項</option>
              {openPrizes.map((p) => (
                <option key={p.id} value={p.id}>{p.name}（剩 {p.remaining}）</option>
              ))}
            </select>
            <div className="actions" style={{ marginTop: "0.75rem" }}>
              <button className="btn" type="button" disabled={busy || rolling} onClick={() => draw(false)}>抽出一位</button>
              <button className="btn ghost" type="button" disabled={busy || rolling} onClick={() => draw(true)}>一次抽完</button>
              <button className="btn ghost" type="button" disabled={busy} onClick={() => reset("draws")}>重置開獎紀錄</button>
              <button className="btn danger" type="button" disabled={busy} onClick={() => reset("all")}>清空全部</button>
            </div>
          </div>
        </section>

        <section className="card">
          <h2>4. 查詢 ID</h2>
          <form onSubmit={lookup}>
            <label htmlFor="lookup">輸入自己的 ID</label>
            <input
              id="lookup"
              value={lookupCode}
              onChange={(e) => setLookupCode(e.target.value)}
              placeholder="例如 A001"
            />
            <div className="row">
              <button className="btn" disabled={busy} type="submit">查詢結果</button>
            </div>
          </form>
          {lookupMsg && <div className="lookup-result">{lookupMsg}</div>}
        </section>

        <section className="card">
          <h2>5. 中獎名單</h2>
          <ul className="draw-list">
            {state.draws.length === 0 && <li className="muted">尚未開獎</li>}
            {state.draws.map((d, i) => (
              <li key={d.id}>
                <span>{d.code}</span>
                <span className="ok">{d.prize_name}</span>
                <span className="muted">#{state.draws.length - i}</span>
              </li>
            ))}
          </ul>
        </section>
      </div>

      {error && <p className="err">{error}</p>}

      <div className={`overlay ${popup ? "show" : ""}`} onClick={() => setPopup(null)}>
        <div className="popup" onClick={(e) => e.stopPropagation()}>
          <MapleLeaf size={36} />
          <p className="muted">聖誕禮物送到！</p>
          <div className="big">{popup?.code}</div>
          <p>{popup?.prize_name}</p>
          <button className="btn" type="button" style={{ marginTop: "1rem" }} onClick={() => setPopup(null)}>
            收下禮物
          </button>
        </div>
      </div>
      <p className="footer-note">楓葉村聖誕夜 · 祝每位冒險家都抽到喜歡的禮物</p>
    </div>
    </>
  );
}
