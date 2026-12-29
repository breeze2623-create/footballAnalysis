"use client";

import { useMemo, useRef, useState } from "react";
import { CARD, type Finding, rearranged } from "@/lib/coach";
import { getsThePattern } from "@/lib/grade";
import { survey } from "@/lib/rule";
import { frozen, leadIn } from "@/lib/scenes";
import type { XY } from "@/lib/types";
import { Board } from "../board";
import { spanOf } from "../scene-view";
import { type Line, Say, Talk } from "../ui";

const TARGET = 6;
const ENOUGH = 2;

/** 第 3 步：摆一摆。学员当红队教练，堵一个，看哪里又空了。 */
export function Rearrange({ onHint, done }: { onHint: () => void; done: (r: { found: string[]; pattern: string }) => void }) {
  const scene = useMemo(() => leadIn("A"), []);
  const base = useMemo(() => frozen(scene), [scene]);
  const [red, setRed] = useState(base.red);
  const [found, setFound] = useState<Finding[]>([]);
  const [say, setSay] = useState("现在你是红队教练。拖动红队球员，把 6 号堵上，随便你动谁。");
  const [text, setText] = useState("");
  const [tries, setTries] = useState(0);
  const [talk, setTalk] = useState<Line[]>([]);
  const [card, setCard] = useState(false);
  const before = useRef(survey(base));

  const now = useMemo(() => survey({ ...base, red }), [base, red]);
  const free = now.ahead.length ? now.ahead : now.carrierLoose ? [base.carrier] : now.keeper !== null ? [now.keeper] : [];
  const moved = red.some((r, i) => r.at !== base.red[i].at);

  const drag = (n: number, to: XY) => setRed((x) => x.map((r) => (r.n === n ? { ...r, at: to } : r)));
  const drop = (n: number) => {
    const back = red.filter((r) => !r.gk && r.at[0] >= 60).length;
    const r = rearranged(before.current, now, n, TARGET, back);
    before.current = now;
    setSay(r.say);
    setTalk([]);
    const f = r.found;
    if (f) setFound((x) => (x.some((y) => y.key === f.key) ? x : [...x, f]));
  };
  const restore = () => {
    setRed(base.red);
    before.current = survey(base);
    setSay("恢复原样了，6 号又空着。换一种堵法试试。");
  };
  const send = () => {
    const mine: Line = { who: "me", text: text.trim() };
    const ok = getsThePattern(text);
    if (ok || tries > 0) {
      setTalk((x) => [...x, mine, { who: "coach", text: ok ? "说到点子上了。收下这张识局卡：" : "可以这样记，收下这张识局卡：" }]);
      setCard(true);
    } else {
      setTries(1);
      onHint();
      setTalk((x) => [...x, mine, { who: "coach", text: "再补半句：堵住一个人之后，发生了什么？" }]);
      setText("");
    }
  };

  const ready = found.length >= ENOUGH;
  if (card) {
    return (
      <>
        <div className="talk">
          {talk.slice(-2).map((l) => (
            <Say key={l.who} {...l} />
          ))}
          <article className="card">
            <h2>识局卡 · 谁空着</h2>
            <p className="line">{CARD.line}</p>
            <dl>
              <dt>怎么看</dt>
              <dd>
                {CARD.see.map(([a, b]) => (
                  <span key={a}>
                    <b>{a}</b>：{b}
                  </span>
                ))}
              </dd>
              <dt>为什么</dt>
              <dd>{CARD.why}</dd>
              <dt>怎么破解</dt>
              <dd>{CARD.beat}</dd>
            </dl>
          </article>
        </div>
        <div className="dock">
          <button type="button" className="go" onClick={() => done({ found: found.map((f) => f.key), pattern: text.trim() })}>
            下一步：换新画面练
          </button>
        </div>
      </>
    );
  }
  return (
    <>
      <div className="frame">
        <Board
          moment={{ ...base, red }}
          pitch={scene.pitch}
          span={spanOf(scene)}
          marks={{ free, screened: now.screened }}
          onDrag={drag}
          onDrop={drop}
          label="俯视战术板，可以拖动红队球员"
        />
        {moved && (
          <button type="button" className="chip" onClick={restore}>
            恢复原样
          </button>
        )}
      </div>
      <Talk lines={[...(talk.length ? talk : [{ who: "coach" as const, text: say }])]}>
        {talk.length === 0 && (
          <ul className="found" aria-label="找到的新漏洞">
            {found.map((f) => (
              <li key={f.key}>{f.label}</li>
            ))}
            {Array.from({ length: Math.max(ENOUGH - found.length, 0) }, (_, i) => (
              <li key={i} data-empty>
                新漏洞 {found.length + i + 1}
              </li>
            ))}
          </ul>
        )}
        {talk.length === 0 && now.screened.length > 0 && <p className="note">虚线圈：没人管，但传球路线被挡住了。</p>}
      </Talk>
      <div className="dock">
        {ready ? <p className="ask">你发现了什么规律？用一句话说说。</p> : <p className="ask">黄圈是空着的人。再找 {ENOUGH - found.length} 个新漏洞。</p>}
        {ready && (
          <form
            className="write"
            onSubmit={(e) => {
              e.preventDefault();
              if (text.trim()) send();
            }}
          >
            <input value={text} onChange={(e) => setText(e.target.value)} placeholder="堵住了一个人，结果……" aria-label="你发现的规律" enterKeyHint="send" maxLength={120} />
            <button type="submit" disabled={!text.trim()}>
              发送
            </button>
          </form>
        )}
      </div>
    </>
  );
}
