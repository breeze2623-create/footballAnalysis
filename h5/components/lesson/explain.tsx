"use client";

import { useMemo, useState } from "react";
import { gradeSaid, SENT_TO, useModel, type Verdict } from "@/lib/ask-coach";
import { MODEL_ANSWER } from "@/lib/coach";
import { type Point, POINT_LABEL } from "@/lib/grade";
import { change } from "@/lib/scenes";
import { usePlay } from "@/lib/use-play";
import { SceneView } from "../scene-view";
import { type Line, Say, Talk } from "../ui";

const LEVEL = ["只说了印象", "说出了现象", "说出了人和人的关系", "用画面说清了因果", "连下一步都想到了"];
const POINTS: Point[] = ["left", "open", "why", "lane", "next"];

/** 第 5 步：说给教练听。打分，追问一句缺的那块；还没讲全，教练再示范一遍。 */
export function Explain({ done }: { done: (said: { text: string; score: number }) => void }) {
  const scene = useMemo(() => change("C"), []);
  const { t, playing, replay } = usePlay(scene.freeze / scene.fps, { key: scene.id });
  const [text, setText] = useState("");
  const [said, setSaid] = useState<string[]>([]);
  const [result, setResult] = useState<Verdict | null>(null);
  const [busy, setBusy] = useState(false);
  const [enough, setEnough] = useState(false);
  const model = useModel();

  const send = async () => {
    const all = [...said, text.trim()];
    setSaid(all);
    setText("");
    setBusy(true);
    const r = await gradeSaid(all.join("。"));
    // 补一句只会加分，不会因为第二次说得短就扣分
    setResult((old) => (old && old.score > r.score ? { ...r, score: old.score, hit: old.hit } : r));
    setBusy(false);
  };

  const over = result !== null && (result.score === 4 || said.length > 1 || enough);
  const lines: Line[] = [
    {
      who: "coach",
      text: playing
        ? "红队换了一种堵法：10 号回去看 6 号，11 号跳出来逼 4 号。"
        : "用自己的话讲给我听：为什么是 2 号空着？红队要是派人去补，下一个空出来的会是谁？",
    },
    ...said.map((s): Line => ({ who: "me", text: s })),
  ];
  if (busy) lines.push({ who: "coach", text: "我听听……" });

  return (
    <>
      <div className={`frame ${result ? "small" : "mid"}`}>
        <SceneView scene={scene} index={t * scene.fps} marks={playing ? {} : { free: [scene.answer] }} />
        {!playing && !result && (
          <button type="button" className="chip" onClick={replay}>
            再看一遍
          </button>
        )}
      </div>
      <Talk lines={lines}>
        {result && !busy && (
          <>
            <section className="card score">
              <h2>
                {result.score} 分<small>满分 4 分 · {LEVEL[result.score]}</small>
              </h2>
              <ul className="ticks">
                {POINTS.map((p) => (
                  <li key={p} data-ok={result.hit.includes(p)}>
                    {POINT_LABEL[p]}
                  </li>
                ))}
              </ul>
            </section>
            {over && result.score < 4 ? <Say who="coach" text={MODEL_ANSWER} /> : result.say && <Say who="coach" text={result.say} />}
          </>
        )}
      </Talk>
      <div className="dock">
        {over && !busy ? (
          <button type="button" className="go" onClick={() => done({ text: said.join("。"), score: result.score })}>
            下一步：带去看球
          </button>
        ) : (
          <>
            <form
              className="write"
              onSubmit={(e) => {
                e.preventDefault();
                if (text.trim() && !busy) void send();
              }}
            >
              <textarea
                value={text}
                onChange={(e) => setText(e.target.value)}
                rows={result ? 2 : 3}
                maxLength={300}
                disabled={playing || busy}
                placeholder={result ? "补一句……" : "可以用键盘上的语音输入，说上 30 秒"}
                aria-label="讲给教练听"
              />
              <button type="submit" disabled={!text.trim() || busy}>
                {result ? "补上" : "讲完了"}
              </button>
            </form>
            {result && !busy ? (
              <button type="button" className="quiet" onClick={() => setEnough(true)}>
                不补了，听教练讲一遍
              </button>
            ) : (
              model && <p className="tally">{SENT_TO}</p>
            )}
          </>
        )}
      </div>
    </>
  );
}
