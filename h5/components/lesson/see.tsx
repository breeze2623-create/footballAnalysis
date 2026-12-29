"use client";

import { useMemo, useState } from "react";
import { afterRace, askedAbout, metres, reasons, whoFirst } from "@/lib/coach";
import { REACTION, RUN_SPEED, survey } from "@/lib/rule";
import { frozen, leadIn, lerp } from "@/lib/scenes";
import type { Confidence } from "@/lib/store";
import type { Moment } from "@/lib/types";
import { usePlay } from "@/lib/use-play";
import { Ask } from "../ask";
import { SceneView } from "../scene-view";
import { Choices, Conditions, type Line, Talk } from "../ui";

const FREE = 6;
/** 两名前锋身后、中场线前后的那块地方，蓝队 3 个人，红队 2 个人。 */
const POCKET: [number, number, number, number] = [39.5, 60, 17, 51];
const COUNT = "看黄框，两名前锋身后。蓝队几个人，红队几个人？";
const SLOW = 1.6;

type Stage = "race" | "racing" | "raced" | "count" | "who" | "done";

/** 第 2 步：看见。用画面里的事实反问，让学员自己数出多出来的人。 */
export function See({ first, onHint, done }: { first: { pick: number; confidence: Confidence }; onHint: () => void; done: () => void }) {
  const scene = useMemo(() => leadIn("A"), []);
  const m = useMemo(() => frozen(scene), [scene]);
  const all = useMemo(() => survey(m), [m]);
  const v = all.all.get(first.pick)!;
  const straight = first.pick === FREE || v.gk;

  const [stage, setStage] = useState<Stage>(straight ? "count" : "race");
  const [lines, setLines] = useState<Line[]>(() => {
    if (first.pick === FREE) {
      const open = first.confidence === "guess" ? "选对了，不过你说是猜的，这次先不算。我们看看他为什么空着。" : "选对了。光选对还不够，得说得出他为什么空着。";
      return [{ who: "coach", text: open }, { who: "coach", text: COUNT }];
    }
    if (v.gk) {
      return [{ who: "coach", text: `门将确实没人管，传给他不算错，只是球往后走了 ${metres(-v.gain)}。先往前找，前面没有再往后找。` }, { who: "coach", text: COUNT }];
    }
    return [{ who: "coach", text: whoFirst(v) }];
  });
  const [blue, setBlue] = useState<number | null>(null);
  const [red, setRed] = useState<number | null>(null);
  const [miss, setMiss] = useState(0);
  const [guess, setGuess] = useState(true);
  const [asked, setAsked] = useState<number | null>(null);
  const [tail, setTail] = useState<Line[]>([]);
  const say = (...l: Line[]) => setLines((x) => [...x, ...l]);

  const meet = Math.min(v.flight, v.marker.arrive);
  const race = usePlay((meet + 0.1) * SLOW, {
    key: "race",
    auto: false,
    onEnd: () => {
      setStage("raced");
      say({ who: "coach", text: afterRace(v, guess) });
    },
  });
  const pass = usePlay(all.all.get(FREE)!.flight * SLOW, { key: "pass", auto: false });

  const start = m.blue.find((b) => b.n === m.carrier)!.at;
  const spot = (n: number) => m.blue.find((b) => b.n === n)!.at;
  const shown: Moment = useMemo(() => {
    if (stage === "racing" || stage === "raced") {
      const t = race.t / SLOW;
      const run = Math.min(Math.max(t - REACTION, 0) * RUN_SPEED, v.marker.away - 3);
      return {
        ...m,
        ball: lerp(start, spot(v.n), Math.min(t / v.flight, 1)),
        red: m.red.map((r) => (r.n === v.marker.n ? { ...r, at: lerp(r.at, spot(v.n), Math.max(run, 0) / v.marker.away) } : r)),
      };
    }
    if (stage === "done") return { ...m, ball: lerp(start, spot(FREE), pass.t / (all.all.get(FREE)!.flight * SLOW)) };
    return m;
  }, [stage, race.t, pass.t]);

  const finish = (text: string) => {
    say({ who: "coach", text });
    setStage("done");
    pass.replay();
  };
  const count = (b: number | null, r: number | null) => {
    setBlue(b);
    setRed(r);
    if (b === null || r === null) return;
    if (b === 3 && r === 2) {
      say({ who: "me", text: "3 个打 2 个" }, { who: "coach", text: "对，多出来一个。是谁？在黄框里点一下他。" });
      setStage("who");
    } else if (miss === 0) {
      setMiss(1);
      setBlue(null);
      setRed(null);
      say({ who: "me", text: `蓝队 ${b} 个，红队 ${r} 个` }, { who: "coach", text: "再数一遍，只数黄框里面的。" });
    } else {
      say({ who: "coach", text: "黄框里是蓝队 8 号、10 号、6 号，红队 6 号、8 号，3 个打 2 个。多出来的是谁？点一下他。" });
      setStage("who");
    }
    if (b === 3 && r === 2) setMiss(0);
  };
  const name = (n: number) => {
    if (n === FREE) return finish("对，就是 6 号。三个条件他都满足：");
    const w = all.all.get(n)!;
    const inside = n === 8 || n === 10;
    if (miss >= 2) {
      onHint();
      return finish("是 6 号。红队两名中场各看一个人，他站在中间没人管。");
    }
    setMiss(miss + 1);
    say({ who: "coach", text: inside ? `红队 ${w.marker.n} 号离 ${n} 号只有 ${metres(w.marker.away)}，他有人管。再找找。` : "先看黄框里面的人。" });
  };
  const give = () => {
    onHint();
    finish("是 6 号。红队两名前锋去逼中卫，两名中场各看一个人，他站在中间没人管。后面换个画面，你来找。");
  };

  const ask = (n: number) => {
    setAsked(n);
    setTail((x) => [...x, { who: "me", text: `那 ${n} 号呢？` }, { who: "coach", text: askedAbout(n, FREE, all) }]);
  };

  const racing = stage === "race" || stage === "racing" || stage === "raced";
  return (
    <>
      <SceneView
        scene={scene}
        index={scene.freeze}
        moment={shown}
        marks={{
          picked: racing ? v.n : asked,
          pass: stage === "racing" || stage === "raced" ? v.n : stage === "done" ? FREE : null,
          zone: stage === "count" || stage === "who" ? POCKET : null,
          free: stage === "done" ? [FREE] : [],
          runs: stage === "racing" || stage === "raced" ? [{ from: m.red.find((r) => r.n === v.marker.n)!.at, to: spot(v.n) }] : [],
        }}
        onPick={stage === "who" ? name : stage === "done" ? ask : undefined}
      />
      <Talk lines={lines} tail={tail}>
        {stage === "done" && <Conditions items={reasons(all.all.get(FREE)!)} />}
      </Talk>
      <div className="dock">
        {stage === "race" && (
          <Choices
            label="谁先到"
            options={[
              { value: "red", label: `红队 ${v.marker.n} 号先到` },
              { value: "ball", label: "球先到" },
            ]}
            onPick={(x) => {
              setGuess(x === "red");
              say({ who: "me", text: x === "red" ? `红队 ${v.marker.n} 号先到` : "球先到" });
              setStage("racing");
              race.replay();
            }}
          />
        )}
        {stage === "racing" && <p className="ask">慢放给你看……</p>}
        {stage === "raced" && (
          <button
            type="button"
            className="go"
            onClick={() => {
              say({ who: "coach", text: COUNT });
              setStage("count");
            }}
          >
            那谁空着？
          </button>
        )}
        {stage === "count" && (
          <>
            <Choices label="黄框里蓝队几个人" value={blue} options={[2, 3, 4].map((n) => ({ value: n, label: `蓝队 ${n} 个` }))} onPick={(n) => count(n, red)} />
            <Choices label="黄框里红队几个人" value={red} options={[1, 2, 3].map((n) => ({ value: n, label: `红队 ${n} 个` }))} onPick={(n) => count(blue, n)} />
          </>
        )}
        {(stage === "count" || stage === "who") && (
          <button type="button" className="quiet" onClick={give}>
            直接告诉我
          </button>
        )}
        {stage === "done" && (
          <>
            <button type="button" className="go" onClick={done}>
              下一步：换你来堵
            </button>
            <Ask scene={scene.id} onTalk={setTail} />
          </>
        )}
      </div>
    </>
  );
}
