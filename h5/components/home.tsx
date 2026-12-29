"use client";

import Link from "next/link";
import { useEffect, useMemo, useState } from "react";
import { leadIn } from "@/lib/scenes";
import { useStore } from "@/lib/store";
import { usePlay } from "@/lib/use-play";
import { Board } from "./board";
import { momentAt } from "@/lib/scenes";
import { Nav } from "./nav";

export function Home() {
  const state = useStore();
  const taught = !!state?.lesson.doneAt;
  const begun = !!state?.lesson.first;
  const steps = [
    { href: "/quiz/pre", name: "课前小测", note: "10 个真实画面，约 3 分钟", done: !!state?.pre },
    { href: "/lesson", name: "上课", note: begun && !taught ? `学到第 ${state!.lesson.step + 1} 步，接着来` : "六步，约 15 分钟", done: taught },
    { href: "/quiz/post", name: "课后小测", note: "换 10 个新画面，和课前比", done: !!state?.post },
    { href: "/watch", name: "带去看球", note: "看一场真球，记下 3 次", done: (state?.watch.notes.length ?? 0) >= 3 },
  ];
  // 上过课就不再催课前小测，那时做已经比不出变化了
  const now = steps.findIndex((s, i) => !s.done && !(i === 0 && begun));
  const next = steps[now] ?? null;
  return (
    <main className="stage">
      <div className="scroll home">
        <p className="brand">读懂比赛 · 样课</p>
        <h1>谁空着</h1>
        <p className="lead">中卫拿球，22 个人都在动。哪个队友空着？学完这一课，你能在 10 秒内找到他。</p>
        <Hero />
        {state && (
          <Link className="go" href={next?.href ?? "/me"}>
            {!next ? "看学习记录" : now === 0 ? "从课前小测开始" : now === 1 && begun ? "接着上课" : `去${next.name}`.replace("去带去看球", "打开陪看")}
          </Link>
        )}
        {state && now === 0 && (
          <Link className="quiet" href="/lesson">
            跳过小测，直接上课
          </Link>
        )}
        <ol className="path">
          {steps.map((s, i) => (
            <li key={s.href} data-done={s.done} data-now={!!state && i === now}>
              <Link href={s.href}>
                <b>{s.name}</b>
                <span>{s.done ? "完成" : s.note}</span>
              </Link>
            </li>
          ))}
        </ol>
      </div>
      <Nav />
    </main>
  );
}

/** 首页上循环播放场景 A，定格时露出问题。 */
function Hero() {
  const scene = useMemo(() => leadIn("A"), []);
  const [round, setRound] = useState(0);
  const { t, playing } = usePlay(scene.freeze / scene.fps, { key: String(round) });
  useEffect(() => {
    if (playing) return;
    const id = setTimeout(() => setRound((r) => r + 1), 2600);
    return () => clearTimeout(id);
  }, [playing]);
  return (
    <div className="hero" aria-hidden>
      <Board moment={momentAt(scene, t * scene.fps)} pitch={scene.pitch} span={[19, 59]} label="" />
      <span data-on={!playing}>4 号该传给谁？</span>
    </div>
  );
}
