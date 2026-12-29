"use client";

import Link from "next/link";
import { useMemo, useState } from "react";
import { useModel } from "@/lib/ask-coach";
import { reasons, whyNot } from "@/lib/coach";
import { survey } from "@/lib/rule";
import { frozen, quizForm } from "@/lib/scenes";
import { type QuizItem, reset, score, type State, useStore } from "@/lib/store";
import { minutes, report, stars } from "@/lib/summary";
import { Nav } from "./nav";
import { SceneView } from "./scene-view";
import { Conditions, Cross } from "./ui";

export function Me() {
  const s = useStore();
  const model = useModel();
  const [review, setReview] = useState(false);
  if (!s) return <main className="stage" />;
  const wrong = s.post ? [...(s.pre?.items ?? []), ...s.post.items].filter((i) => !i.ok) : [];
  if (review && wrong.length) return <Review wrong={wrong} onClose={() => setReview(false)} />;

  const nothing = !s.pre && !s.post && !s.lesson.first && !s.watch.notes.length;
  return (
    <main className="stage">
      <header className="bar">
        <b>我的</b>
      </header>
      <div className="scroll">
        {nothing ? (
          <p className="lead">还没有记录。先去上课，再回来看前后变化。</p>
        ) : (
          <>
            <Compare s={s} />
            {wrong.length > 0 && (
              <button type="button" className="go plain" onClick={() => setReview(true)}>
                回看答错的 {wrong.length} 个画面
              </button>
            )}
            <section className="card">
              <h2>三颗星</h2>
              <ul className="ticks">
                {stars(s).map((x) => (
                  <li key={x.name} data-ok={x.on}>
                    <b>{x.name}</b>：{x.need}
                  </li>
                ))}
              </ul>
            </section>
            {s.lesson.practice.length > 0 && (
              <section className="card">
                <h2>上课</h2>
                <dl className="facts">
                  <dt>用时</dt>
                  <dd>{minutes(s.lesson.ms)} 分钟</dd>
                  <dt>变式练</dt>
                  <dd>
                    {s.lesson.practice.filter((p) => p.ok).length}/{s.lesson.practice.length}
                  </dd>
                  <dt>说给教练听</dt>
                  <dd>{s.lesson.said ? `${s.lesson.said.score} 分` : "—"}</dd>
                  <dt>要提示</dt>
                  <dd>{s.lesson.hints} 次</dd>
                </dl>
              </section>
            )}
            <Copy text={report(s)} />
          </>
        )}
        <p className="note">记录只存在这台手机的浏览器里。{model ? "只有你讲给教练和问教练的话，会发给 DeepSeek 来回答。" : "什么都不会上传。"}</p>
        <p className="note">
          小测和部分练习的画面来自{" "}
          <a href="https://github.com/SkillCorner/opendata" target="_blank" rel="noreferrer">
            SkillCorner Open Data
          </a>
          ，按{" "}
          <a href="/skillcorner-license.txt" target="_blank">
            MIT 许可
          </a>
          使用。标准答案由规则算出，还没有请持证教练审过。
        </p>
        {!nothing && (
          <button type="button" className="quiet" onClick={() => confirm("清空全部记录，从头再来？") && reset()}>
            清空记录，从头再来
          </button>
        )}
      </div>
      <Nav />
    </main>
  );
}

function Compare({ s }: { s: State }) {
  if (!s.post) {
    return (
      <section className="card">
        <h2>前后对比</h2>
        <p>{s.pre ? "课前小测做过了，先不说对错。上完课做课后小测，两次一起看。" : "课前没做小测，做完课后小测能看到这次的成绩。"}</p>
        {s.lesson.doneAt && (
          <Link className="go" href="/quiz/post">
            做课后小测
          </Link>
        )}
      </section>
    );
  }
  const rows = [
    { name: "合计", pre: score(s.pre), post: score(s.post) },
    { name: "俯视", pre: score(s.pre, "top"), post: score(s.post, "top") },
    { name: "转播画面", pre: score(s.pre, "tv"), post: score(s.post, "tv") },
  ];
  const [all] = rows;
  const gain = all.post.right - all.pre.right;
  return (
    <section className="card compare">
      <h2>
        {!s.pre ? `课后答对 ${all.post.right} 个` : gain > 0 ? `比课前多答对 ${gain} 个` : gain === 0 ? "和课前一样多" : `比课前少答对 ${-gain} 个`}
      </h2>
      <table>
        <thead>
          <tr>
            <th />
            <th>课前</th>
            <th>课后</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.name}>
              <th>{r.name}</th>
              <td>{s.pre ? `${r.pre.right}/${r.pre.of}` : "—"}</td>
              <td>
                {r.post.right}/{r.post.of}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="note">两次用的画面不同，题型和难度尽量配平。只有 10 题，差一两个不说明问题。</p>
    </section>
  );
}

function Copy({ text }: { text: string }) {
  const [done, setDone] = useState<"" | "ok" | "manual">("");
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text);
      setDone("ok");
    } catch {
      setDone("manual");
    }
  };
  return (
    <section className="card">
      <h2>发给一起学的朋友</h2>
      {done === "manual" ? <textarea readOnly rows={8} value={text} aria-label="学习记录" onFocus={(e) => e.target.select()} /> : <p className="soft">把成绩、用时和看球记录复制成一段文字。</p>}
      <button type="button" className="go plain" onClick={copy}>
        {done === "ok" ? "复制好了" : done === "manual" ? "长按上面的文字复制" : "复制学习记录"}
      </button>
    </section>
  );
}

function Review({ wrong, onClose }: { wrong: QuizItem[]; onClose: () => void }) {
  const [i, setI] = useState(0);
  const item = wrong[i];
  const scene = useMemo(() => [...quizForm("a"), ...quizForm("b")].find((s) => s.id === item.id)!, [item.id]);
  const all = useMemo(() => survey(frozen(scene)), [scene]);
  return (
    <main className="stage">
      <header className="bar">
        <b>回看</b>
        <span>
          {i + 1}/{wrong.length}
        </span>
        <button type="button" onClick={onClose} aria-label="关闭回看">
          <Cross />
        </button>
      </header>
      <SceneView scene={scene} index={scene.freeze} marks={{ picked: item.pick, free: [scene.answer], pass: scene.answer }} />
      <div className="talk">
        <p className="say coach">
          {item.pick === null ? "这题没来得及答。" : whyNot(all.all.get(item.pick)!, all)}空着的是蓝队 {scene.answer} 号。
        </p>
        <Conditions items={reasons(all.all.get(scene.answer)!)} />
        <p className="note">
          真实比赛：{scene.match}，{scene.date}，{scene.clock}
        </p>
      </div>
      <div className="dock">
        <button type="button" className="go" onClick={() => (i + 1 < wrong.length ? setI(i + 1) : onClose())}>
          {i + 1 < wrong.length ? "下一个" : "看完了"}
        </button>
      </div>
    </main>
  );
}
