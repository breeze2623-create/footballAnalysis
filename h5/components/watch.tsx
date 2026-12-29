"use client";

import { useEffect, useState } from "react";
import { WHO_IS_FREE } from "@/lib/coach";
import { type Note, update, useStore, type WatchState } from "@/lib/store";
import { Nav } from "./nav";

const WHO = ["边后卫", "另一名中卫", "中场", "门将", "别的位置"];
const GOAL = 3;

export const clock = (sec: number) => `${String(Math.floor(sec / 60)).padStart(2, "0")}:${String(Math.floor(sec % 60)).padStart(2, "0")}`;
const patch = (p: Partial<WatchState>) => update((s) => ({ ...s, watch: { ...s.watch, ...p } }));

/** 每半秒走一次的比赛时间；用时间戳算，锁屏再打开也不会慢。 */
function useMatchClock(w: WatchState | undefined): number {
  const [now, setNow] = useState(0);
  const on = w?.startedAt != null;
  useEffect(() => {
    if (!on) return;
    const tick = () => setNow(Date.now());
    tick();
    const id = setInterval(tick, 500);
    return () => clearInterval(id);
  }, [on]);
  return w?.startedAt != null ? Math.max((Math.max(now, w.startedAt) - w.startedAt) / 1000 + w.offset, 0) : 0;
}

/** 看球时别让屏幕自己关掉。浏览器不支持就算了，不影响计时。 */
function useAwake(on: boolean) {
  useEffect(() => {
    if (!on || !("wakeLock" in navigator)) return;
    let lock: WakeLockSentinel | null = null;
    const take = () => {
      if (document.visibilityState === "visible") navigator.wakeLock.request("screen").then((l) => (lock = l), () => {});
    };
    take();
    document.addEventListener("visibilitychange", take);
    return () => {
      document.removeEventListener("visibilitychange", take);
      void lock?.release();
    };
  }, [on]);
}

export function Watch() {
  const w = useStore()?.watch;
  const sec = useMatchClock(w);
  const [open, setOpen] = useState<string | null>(null);
  useAwake(w?.startedAt != null);
  if (!w) return <main className="stage" />;

  const running = w.startedAt !== null;
  const shift = (d: number) => patch({ offset: Math.max(w.offset + d, w.offset - sec) });
  const add = (who: string) => {
    const note: Note = { id: String(Date.now()), sec: Math.floor(sec), who, why: "" };
    patch({ notes: [...w.notes, note] });
    setOpen(note.id);
  };
  const edit = (id: string, why: string) => patch({ notes: w.notes.map((n) => (n.id === id ? { ...n, why } : n)) });
  const again = () => {
    if (w.notes.length === 0 || confirm("清空这场的记录，换一场？")) {
      patch({ startedAt: null, offset: 0, notes: [] });
      setOpen(null);
    }
  };

  return (
    <main className="stage">
      <header className="bar">
        <b>陪看</b>
        <span>{running ? `已记 ${w.notes.length}/${GOAL}` : ""}</span>
      </header>
      <div className="scroll">
        <p className="clock">{clock(sec)}</p>
        {running ? (
          <div className="shift" role="group" aria-label="和转播对时">
            {[
              [-60, "慢 1 分"],
              [-5, "慢 5 秒"],
              [5, "快 5 秒"],
              [60, "快 1 分"],
            ].map(([d, name]) => (
              <button key={d} type="button" onClick={() => shift(d as number)}>
                {name}
              </button>
            ))}
          </div>
        ) : (
          <button type="button" className="go" onClick={() => patch({ startedAt: Date.now(), offset: 0 })}>
            开球了，开始计时
          </button>
        )}
        <section className="card">
          <p className="soft">开场到 30 分钟，只看一件事</p>
          <h2>中卫拿球时，谁空着？</h2>
        </section>
        <div className="who" role="group" aria-label="记下空着的人">
          {WHO.map((n) => (
            <button key={n} type="button" disabled={!running} onClick={() => add(n)}>
              {n}
            </button>
          ))}
        </div>
        {w.notes.length >= GOAL && <Recap notes={w.notes} />}
        {w.notes.length > 0 && (
          <ul className="notes">
            {[...w.notes].reverse().map((n) => (
              <li key={n.id}>
                <button type="button" className="head" onClick={() => setOpen(open === n.id ? null : n.id)} aria-expanded={open === n.id}>
                  <time>{clock(n.sec)}</time>
                  <b>{n.who}</b>
                  <span>{n.why || "补一句：对手后来怎么补的？"}</span>
                </button>
                {open === n.id && (
                  <div className="write">
                    <input value={n.why} onChange={(e) => edit(n.id, e.target.value)} placeholder="比如：9 号回去盯住了他" aria-label="对手后来怎么补的" maxLength={80} />
                    <button type="button" onClick={() => patch({ notes: w.notes.filter((x) => x.id !== n.id) })}>
                      删掉
                    </button>
                  </div>
                )}
              </li>
            ))}
          </ul>
        )}
        <p className="note">比赛在电视或有版权的平台上看。教练看不到转播，这里只帮你计时和记录。</p>
        {running && (
          <button type="button" className="quiet" onClick={again}>
            清空，换一场
          </button>
        )}
      </div>
      <Nav />
    </main>
  );
}

function Recap({ notes }: { notes: Note[] }) {
  const count = WHO.map((who) => ({ who, n: notes.filter((x) => x.who === who).length })).filter((c) => c.n);
  const [a, b] = WHO_IS_FREE;
  return (
    <section className="card">
      <h2>
        记够 {GOAL} 次了：{count.map((c) => `${c.who} ${c.n} 次`).join("，")}
      </h2>
      <p>
        公开数据里{a.who}占 {a.share}%，{b.who}占 {b.share}%。你这场一样吗？中场休息时想三个问题：
      </p>
      <ol>
        <li>空着的为什么是他？防守方把人用在哪了？</li>
        <li>对手后来怎么补的？补完又空出了谁？</li>
        <li>下半场谁会先变？</li>
      </ol>
    </section>
  );
}
