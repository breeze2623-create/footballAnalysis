import { CONFIDENCE_NAME, type QuizResult, score, type State } from "./store";

const clock = (sec: number) => `${Math.floor(sec / 60)}:${String(sec % 60).padStart(2, "0")}`;
export const minutes = (ms: number[]) => Math.max(1, Math.round(ms.reduce((a, b) => a + (b ?? 0), 0) / 60000));

const mean = (q: QuizResult) => {
  const t = q.items.filter((i) => i.pick !== null).map((i) => i.ms);
  return t.length ? `${(t.reduce((a, b) => a + b, 0) / t.length / 1000).toFixed(1)} 秒` : "—";
};

/** 三颗星，标准见 docs/learning-framework.md 第 8 节。第三颗要真人看过才算数，这里只看记没记。 */
export function stars(s: State) {
  return [
    { name: "认得出", need: "课后小测 10 个答对 8 个", on: score(s.post).right >= 8 },
    { name: "讲得清", need: "说给教练听达到 3 分", on: (s.lesson.said?.score ?? 0) >= 3 },
    { name: "用得上", need: "看真球记下 2 次，并写明对手怎么补", on: s.watch.notes.filter((n) => n.why.trim()).length >= 2 },
  ];
}

/** 发给朋友或课程设计者的一段文字。 */
export function report(s: State): string {
  const line = (name: string, q: QuizResult | null) => {
    if (!q) return `${name}：没做`;
    const [all, top, tv] = [score(q), score(q, "top"), score(q, "tv")];
    return `${name}：${all.right}/${all.of}（俯视 ${top.right}/${top.of}，转播 ${tv.right}/${tv.of}），平均 ${mean(q)}`;
  };
  const { lesson, watch } = s;
  const out = ["《谁空着》学习记录", line("课前小测", s.pre), line("课后小测", s.post)];
  if (lesson.first) out.push(`先猜：选了 ${lesson.first.pick} 号，${CONFIDENCE_NAME[lesson.first.confidence]}`);
  if (lesson.practice.length) out.push(`变式练：${lesson.practice.filter((p) => p.ok).length}/${lesson.practice.length}`);
  if (lesson.said) out.push(`说给教练听：${lesson.said.score} 分。“${lesson.said.text}”`);
  if (lesson.ms.length) out.push(`上课用时：${minutes(lesson.ms)} 分钟，每步 ${lesson.ms.map((m) => Math.round((m ?? 0) / 1000)).join("/")} 秒；要提示 ${lesson.hints} 次`);
  if (watch.notes.length) out.push(`看真球：${watch.notes.map((n) => `${clock(n.sec)} ${n.who}${n.why ? `（${n.why}）` : ""}`).join("；")}`);
  return out.join("\n");
}
