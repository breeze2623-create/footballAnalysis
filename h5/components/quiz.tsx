"use client";

import Link from "next/link";
import { useEffect, useMemo, useRef, useState } from "react";
import { type Form, frozen, leadIn, quizForm } from "@/lib/scenes";
import { formFor, type QuizItem, score, update, useStore } from "@/lib/store";
import { usePlay } from "@/lib/use-play";
import type { Scene } from "@/lib/types";
import { SceneView } from "./scene-view";
import { Cross } from "./ui";

const LIMIT = 10;

export function Quiz({ phase }: { phase: "pre" | "post" }) {
  const state = useStore();
  const [form, setForm] = useState<Form | null>(null);
  const [items, setItems] = useState<QuizItem[]>([]);
  const scenes = useMemo(() => (form ? quizForm(form) : []), [form]);
  if (!state) return <main className="stage" />;

  const saved = state[phase];
  const name = phase === "pre" ? "课前小测" : "课后小测";
  if (saved) return <Finished phase={phase} right={score(saved).right} />;
  if (!form) return <Intro name={name} phase={phase} onStart={() => setForm(formFor(phase))} />;

  const scene = scenes[items.length];
  const answer = (pick: number | null, ms: number) => {
    const next = [...items, { id: scene.id, view: scene.view, pick, ok: pick === scene.answer, ms: Math.round(ms) }];
    setItems(next);
    if (next.length === scenes.length) update((s) => ({ ...s, [phase]: { form, at: new Date().toISOString(), items: next } }));
  };
  return (
    <main className="stage quiz">
      <header className="bar">
        <b>{name}</b>
        <span>
          {items.length + 1}/{scenes.length} · {scene.view === "top" ? "俯视" : "转播画面"}
        </span>
        <Link href="/" aria-label="退出小测">
          <Cross />
        </Link>
      </header>
      <Question key={scene.id} scene={scene} onAnswer={answer} />
    </main>
  );
}

function Question({ scene, onAnswer }: { scene: Scene; onAnswer: (pick: number | null, ms: number) => void }) {
  const [pick, setPick] = useState<number | null>(null);
  const [late, setLate] = useState(false);
  const started = useRef(0);
  const { t, playing } = usePlay(scene.freeze / scene.fps, { key: scene.id });
  const latest = useRef({ pick, onAnswer });
  useEffect(() => {
    latest.current = { pick, onAnswer };
  });

  useEffect(() => {
    if (playing) return;
    started.current = performance.now();
    let next: ReturnType<typeof setTimeout>;
    const stop = setTimeout(() => {
      setLate(true);
      next = setTimeout(() => latest.current.onAnswer(latest.current.pick, LIMIT * 1000), 900);
    }, LIMIT * 1000);
    return () => {
      clearTimeout(stop);
      clearTimeout(next);
    };
  }, [playing]);

  return (
    <>
      <div className="timer" aria-hidden>
        {!playing && <i style={{ animationDuration: `${LIMIT}s` }} />}
      </div>
      <SceneView scene={scene} index={t * scene.fps} marks={{ picked: pick }} onPick={playing || late ? undefined : setPick} />
      <div className="dock">
        <p className="ask">{late ? "时间到，看下一个。" : playing ? "看好了，马上定格。" : "谁空着，能让进攻往前走？点一下他。"}</p>
        <button type="button" className="go" disabled={pick === null || playing || late} onClick={() => onAnswer(pick, performance.now() - started.current)}>
          {pick === null ? "先点一名蓝队球员" : `就是 ${pick} 号`}
        </button>
      </div>
    </>
  );
}

function Intro({ name, phase, onStart }: { name: string; phase: "pre" | "post"; onStart: () => void }) {
  const demo = useMemo(() => leadIn("A"), []);
  const [tapped, setTapped] = useState(false);
  return (
    <main className="stage">
      <header className="bar">
        <b>{name}</b>
        <span>约 3 分钟</span>
        <Link href="/" aria-label="返回首页">
          <Cross />
        </Link>
      </header>
      <div className="scroll">
        <h1>10 个真实比赛的瞬间</h1>
        <p className="lead">每个画面先播两秒多，再定格。你有 10 秒，点出那个空着、能让进攻往前走的蓝队球员。</p>
        <ul className="plain">
          <li>蓝队拿球，圆形；红队防守，方形；小白点是球。</li>
          <li>前 5 个是俯视图，蓝队向上攻。后 5 个是转播画面，方向写在画面下面。</li>
          <li>{phase === "pre" ? "不会马上告诉你对错，上完课再一起比。" : "这 10 个画面和课前的不一样，做完就能看到前后对比。"}</li>
        </ul>
        <p className="lead">先试试手感，点一下 7 号：</p>
        <div className="demo">
          <SceneView scene={demo} index={demo.freeze} moment={frozen(demo)} marks={{ picked: tapped ? 7 : null }} onPick={(n) => n === 7 && setTapped(true)} />
        </div>
      </div>
      <div className="dock">
        <button type="button" className="go" onClick={onStart}>
          {tapped ? "点得准，开始" : "开始"}
        </button>
      </div>
    </main>
  );
}

function Finished({ phase, right }: { phase: "pre" | "post"; right: number }) {
  return (
    <main className="stage">
      <div className="center">
        {phase === "pre" ? (
          <>
            <h1>记下了</h1>
            <p className="lead">先不告诉你答对几个。上完课，再做 10 个新画面，两次放在一起看。</p>
            <Link className="go" href="/lesson">
              去上课
            </Link>
          </>
        ) : (
          <>
            <h1>这次答对 {right} 个</h1>
            <p className="lead">去看看和课前比怎么样。</p>
            <Link className="go" href="/me">
              看前后对比
            </Link>
          </>
        )}
        <Link className="quiet" href="/">
          回首页
        </Link>
      </div>
    </main>
  );
}
