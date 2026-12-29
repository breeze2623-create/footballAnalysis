"use client";

import { useMemo, useState } from "react";
import { askedAbout, reasons, whyNot } from "@/lib/coach";
import { survey } from "@/lib/rule";
import { frozen, leadIn, mirror, realScenes } from "@/lib/scenes";
import type { Scene } from "@/lib/types";
import { usePlay } from "@/lib/use-play";
import { Ask } from "../ask";
import { SceneView } from "../scene-view";
import { Conditions, type Line, Talk } from "../ui";

type Item = { scene: Scene; hint?: string; zone?: [number, number, number, number] };
type Answer = { id: string; pick: number; ok: boolean };

const HOLD = 1.2;

/** 前三题给提示，后三题不给；最后两题换成转播视角。 */
function items(): Item[] {
  const [wide, three, trap, keeper] = realScenes("practice");
  return [
    { scene: mirror(leadIn("B")), hint: "看黄框：来逼两名中卫的红队队员，还剩几个？", zone: [24, 41, 14, 54] },
    { scene: mirror(leadIn("C")), hint: "看黄框：红队 7 号刚才站在这里，现在去哪了？", zone: [33, 50, 2, 20] },
    { scene: wide, hint: "红队 10 号往中卫这边冲，左边路就……" },
    { scene: three },
    { scene: trap },
    { scene: keeper },
  ];
}

/** 第 4 步：变式练。答完马上说为什么，真实画面还接着放后来发生了什么。 */
export function Practice({ done }: { done: (answers: Answer[]) => void }) {
  const list = useMemo(items, []);
  const [answers, setAnswers] = useState<Answer[]>([]);
  const [i, setI] = useState(0);
  return (
    <Drill
      key={list[i].scene.id}
      item={list[i]}
      at={i + 1}
      of={list.length}
      right={answers.filter((a) => a.ok).length}
      onAnswer={(a) => setAnswers((x) => [...x, a])}
      onNext={() => (i + 1 < list.length ? setI(i + 1) : done(answers))}
    />
  );
}

function Drill({ item, at, of, right, onAnswer, onNext }: { item: Item; at: number; of: number; right: number; onAnswer: (a: Answer) => void; onNext: () => void }) {
  const { scene, hint, zone } = item;
  const all = useMemo(() => survey(frozen(scene)), [scene]);
  const [pick, setPick] = useState<number | null>(null);
  const [told, setTold] = useState(false);
  const [asked, setAsked] = useState<number | null>(null);
  const [tail, setTail] = useState<Line[]>([]);
  const lead = usePlay(scene.freeze / scene.fps, { key: scene.id });
  const more = (scene.ball.length - 1 - scene.freeze) / scene.fps;
  // 先停一下让人看清答案，再接着放真实比赛里后来发生的事
  const after = usePlay(more + HOLD, { key: `${scene.id}-after`, auto: false });

  const ok = pick === scene.answer;
  const lines: Line[] = [];
  if (lead.playing) lines.push({ who: "coach", text: scene.view === "tv" ? "这次是转播画面，进攻方向写在画面下面。" : "看好了，马上定格。" });
  else if (!told) {
    lines.push({ who: "coach", text: `${scene.carrier} 号拿球，谁空着？${hint ?? ""}` });
  } else {
    lines.push({ who: "coach", text: ok ? `对，就是 ${pick} 号。` : `${whyNot(all.all.get(pick!)!, all)}空着的是蓝队 ${scene.answer} 号。` });
  }
  const free = all.all.get(scene.answer)!;
  // 追问说的是定格那一刻，画面也要回到定格
  const still = asked !== null || more === 0 || after.t < HOLD;
  const ask = (n: number) => {
    setAsked(n);
    setTail((x) => [...x, { who: "me", text: `那 ${n} 号呢？` }, { who: "coach", text: askedAbout(n, scene.answer, all) }]);
  };
  return (
    <>
      <SceneView
        scene={scene}
        index={!told ? lead.t * scene.fps : still ? scene.freeze : scene.freeze + (after.t - HOLD) * scene.fps}
        marks={{
          picked: told ? (asked ?? (ok ? null : pick)) : pick,
          free: told ? [scene.answer] : [],
          pass: told && still ? (asked ?? scene.answer) : null,
          zone: !lead.playing && !told ? (zone ?? null) : null,
        }}
        onPick={lead.playing ? undefined : told ? ask : setPick}
      />
      <Talk lines={lines} tail={tail}>
        {told && (
          <>
            <Conditions items={reasons(free)} />
            {scene.next && (
              <p className="note">
                真实比赛：{scene.match}，{scene.date}，{scene.clock}。{scene.next.t} 秒后，他把球传给了 {scene.next.n} 号。
              </p>
            )}
          </>
        )}
      </Talk>
      <div className="dock">
        {told ? (
          <>
            <button type="button" className="go" onClick={onNext}>
              {at === of ? "下一步：讲给教练听" : "下一个画面"}
            </button>
            <Ask scene={scene.id} onTalk={setTail} />
          </>
        ) : (
          <>
            <button
              type="button"
              className="go"
              disabled={pick === null}
              onClick={() => {
                setTold(true);
                onAnswer({ id: scene.id, pick: pick!, ok });
                if (more > 0) after.replay();
              }}
            >
              {pick === null ? "先点一名蓝队球员" : `就是 ${pick} 号`}
            </button>
            <p className="tally">
              第 {at}/{of} 个画面 · 答对 {right} 个
            </p>
          </>
        )}
      </div>
    </>
  );
}
