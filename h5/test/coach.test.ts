import { describe, expect, it } from "vitest";
import { afterRace, askedAbout, MODEL_ANSWER, reasons, rearranged, whoFirst, whyNot } from "@/lib/coach";
import { getsThePattern, grade } from "@/lib/grade";
import { judge, survey } from "@/lib/rule";
import { frozen, leadIn, realScenes } from "@/lib/scenes";
import type { Moment, XY } from "@/lib/types";

const A = frozen(leadIn("A"));
const put = (m: Moment, moves: Record<number, XY>): Moment => ({ ...m, red: m.red.map((r) => (moves[r.n] ? { ...r, at: moves[r.n] } : r)) });
const back = (m: Moment) => m.red.filter((r) => !r.gk && r.at[0] >= 60).length;

describe("教练说的话", () => {
  it("点了远处的 3 号，用距离和时间反问", () => {
    const v = judge(A, 3);
    expect(whoFirst(v)).toBe("你选了 3 号。球要飞 37 米，约 2.5 秒。红队 7 号离他 12.5 米，约 2.1 秒能到。谁先到？");
    expect(afterRace(v, true)).toBe("对。所以他看着空，其实不空。");
    expect(afterRace(judge(A, 8), false)).toContain("一接球就被贴住");
  });

  it("说清 6 号为什么空着", () => {
    expect(reasons(judge(A, 6))).toEqual([
      { ok: true, name: "有时间", fact: "对手离他 12 米" },
      { ok: true, name: "传得到", fact: "路线没人挡" },
      { ok: true, name: "能往前", fact: "身前空 14 米" },
    ]);
  });

  it("传给门将不算错，但提醒先往前找", () => {
    expect(whyNot(judge(A, 1), survey(A))).toContain("前面还有人空着");
  });

  it("答案公布后追问：问到答案本人和问到别人，说法不同", () => {
    expect(askedAbout(6, 6, survey(A))).toBe("6 号就是空着的那个，三个条件都满足。");
    expect(askedAbout(3, 6, survey(A))).toBe("3 号不算空着：球要飞 2.5 秒，红队 7 号 2.1 秒就能到。");
  });

  it("每个真实画面里，选错任何人都给得出理由", () => {
    for (const s of realScenes("practice")) {
      const m = frozen(s);
      const all = survey(m);
      for (const v of all.all.values()) if (v.n !== s.answer) expect(whyNot(v, all)).toMatch(/^\d+ 号/);
    }
  });
});

describe("摆一摆：红队怎么动，漏洞就去哪", () => {
  const run = (moves: Record<number, XY>, moved: number, from = A) => {
    const m = put(from, moves);
    return rearranged(survey(from), survey(m), moved, 6, back(m));
  };
  it("9 号回撤，5 号空了", () => {
    const r = run({ 9: [46.6, 31.4] }, 9);
    expect(r.found?.key).toBe("p5");
    expect(r.say).toBe("6 号堵上了。可是 5 号空了，原来离他最近的红队 9 号走了。");
  });
  it("10 号回撤，4 号自己没人逼；11 号再跳出来，2 号空了", () => {
    expect(run({ 10: [40.8, 35.9] }, 10).found?.key).toBe("self");
    const m = put(A, { 10: [40.8, 35.9] });
    expect(run({ 11: [35.5, 46] }, 11, m).found?.key).toBe("p2");
  });
  it("接着让 3 号顶上去看 2 号，只剩门将，后场 3 对 3", () => {
    const m = put(A, { 10: [40.8, 35.9], 11: [35.5, 46] });
    const r = run({ 3: [41, 59] }, 3, m);
    expect(r.found?.key).toBe("keeper");
    expect(r.say).toContain("只剩 3 个人对 3 个前锋");
  });
  it("没堵住就说还差多远", () => {
    const r = run({ 8: [58, 44] }, 8);
    expect(r.found).toBeNull();
    expect(r.say).toContain("6 号还空着");
  });
});

describe("说给教练听：规则版打分", () => {
  it("教练自己的示范能拿 4 分，说的每件事画面里都成立", () => {
    expect(grade(MODEL_ANSWER).score).toBe(4);
    const c = frozen(leadIn("C"));
    expect(judge(A, 2).marker.n).toBe(11);
    expect(survey(c).ahead).toEqual([2]);
    expect(judge(c, 7).marker.n).toBe(3);
    const covered = put(c, { 3: [41, 59] });
    expect(judge(covered, 2).free).toBe(false);
    expect(judge(covered, 7).marker.away).toBeGreaterThan(20);
  });

  it.each([
    [0, "红队防得不好。"],
    [0, "蓝队踢得真漂亮"],
    [1, "红队 11 号上来逼 4 号。"],
    [1, "2 号空了"],
    [2, "11 号上去以后，2 号没人管了。"],
    [2, "2号没人管，传球路线也没人挡"],
    [3, "11 号本来看 2 号，他去逼 4 号，2 号就空了。他是从正面冲上去的，没挡住传给 2 号的路线，所以球也传得到。"],
    [3, "因为十一号跑去抢四号了，所以二号就没人防了"],
    [3, "盯2号的11号去逼抢中卫，右后卫就漏了"],
    [4, "11号本来盯着2号，现在去逼4号，2号空了。红队左后卫3号要是出来补，7号身后就空了，下一脚可以打那里。"],
    [4, "因为11去抢4，所以2没人管。如果3号上来补，右边锋就空了"],
  ])("%i 分：%s", (score, text) => {
    expect(grade(text).score).toBe(score);
  });

  it("追问只问缺的那一块", () => {
    expect(grade("2 号空了").ask).toContain("本来是谁在看他");
    expect(grade("红队 11 号上来逼 4 号。").ask).toContain("原来看着的人");
    expect(grade("11 号上去以后，2 号没人管了。").ask).toContain("因为什么");
    expect(grade("因为 11 号去逼 4 号，所以 2 号空了").ask).toContain("谁会空出来");
  });

  it("11 号、12 号里的 1 和 2 不会被当成 2 号", () => {
    expect(grade("12号空了").hit).not.toContain("open");
  });

  it.each(["堵住一个，另一个就空了", "堵了6号别的地方又漏了", "总有人是空的", "按下葫芦浮起瓢", "空位换了个地方", "人不够用，防不过来"])("听得懂规律：%s", (t) => {
    expect(getsThePattern(t)).toBe(true);
  });
  it.each(["6号很厉害", "不知道", "红队应该多跑动"])("没说到规律：%s", (t) => {
    expect(getsThePattern(t)).toBe(false);
  });
});
