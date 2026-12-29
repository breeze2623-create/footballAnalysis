import { describe, expect, it } from "vitest";
import { HALF_H, inShot, lens } from "@/lib/camera";
import { judge, survey } from "@/lib/rule";
import { along, change, type CoreId, frozen, leadIn, mirror, quizForm, realScenes } from "@/lib/scenes";
import type { Moment, Scene, XY } from "@/lib/types";

const at = (id: CoreId) => frozen(leadIn(id));
const move = (m: Moment, n: number, to: XY): Moment => ({ ...m, red: m.red.map((r) => (r.n === n ? { ...r, at: to } : r)) });

describe("四个核心场景", () => {
  it.each([["A", 6], ["B", 5], ["C", 2], ["D", 1]] as [CoreId, number][])("场景 %s 空着的是 %i 号", (id, n) => {
    expect(survey(at(id)).answer).toEqual([n]);
    expect(leadIn(id).answer).toBe(n);
  });

  it("左右镜像后，答案换成另一侧对应的号码", () => {
    expect(survey(frozen(mirror(leadIn("B")))).answer).toEqual([4]);
    expect(survey(frozen(mirror(leadIn("C")))).answer).toEqual([3]);
  });

  it("样课里写的数字和场景对得上", () => {
    const m = at("A");
    const far = judge(m, 3);
    expect(far.pass).toBeCloseTo(36.9, 1);
    expect(far.flight).toBeCloseTo(2.5, 1);
    expect(far.marker.n).toBe(7);
    expect(far.marker.away).toBeCloseTo(12.5, 1);
    expect(far.marker.arrive).toBeCloseTo(2.1, 1);
    expect(judge(m, 1).gain).toBe(-22);
    expect(judge(m, 6).marker.away).toBeGreaterThanOrEqual(12);
    // 除了 6 号和门将，每个人都是对手先到，课上才能问“谁先到”
    for (const v of survey(m).all.values()) if (![1, 6].includes(v.n)) expect(v.marker.arrive).toBeLessThan(v.flight);
  });

  it("10 号单独回撤，持球的 4 号自己就没人逼了", () => {
    const s = survey(move(at("A"), 10, [40.8, 35.9]));
    expect(s.ahead).toEqual([]);
    expect(s.carrierLoose).toBe(true);
    expect(survey(at("A")).carrierLoose).toBe(false);
  });

  it("开头 3 秒里球从 5 号脚下传到 4 号脚下", () => {
    const s = leadIn("A");
    const feet = (n: number, i: number) => along(s.blue.find((b) => b.n === n)!.p, i);
    expect(along(s.ball, 0)).toEqual(feet(5, 0));
    expect(along(s.ball, s.freeze)).toEqual(feet(4, s.freeze));
    expect(frozen(change("C")).red).toEqual(frozen(leadIn("C")).red);
  });
});

describe("真实比赛画面", () => {
  const all: Scene[] = [...quizForm("a"), ...quizForm("b"), ...realScenes("practice")];

  it.each(all.map((s) => [s.id, s] as const))("%s 只有一个答案，而且和别人拉得开", (_, s) => {
    const r = survey(frozen(s));
    expect(r.answer).toEqual([s.answer]);
    expect(s.blue).toHaveLength(11);
    expect(s.red).toHaveLength(11);
  });

  it("两套小测题型一样多", () => {
    const shape = (f: "a" | "b") => quizForm(f).map((s) => `${s.view}-${s.kind}`).sort();
    expect(shape("a")).toEqual(shape("b"));
    expect(quizForm("a").map((s) => s.view)).toEqual([...Array(5).fill("top"), ...Array(5).fill("tv")]);
  });

  it("两套小测和变式练没有重复的画面", () => {
    expect(new Set(all.map((s) => s.id)).size).toBe(24);
  });

  it.each(all.filter((s) => s.view === "tv").map((s) => [s.id, s] as const))("%s 转播画面里看得到持球人和答案", (_, s) => {
    const shoot = lens(s.cam!, s.pitch, s.freeze);
    const m = frozen(s);
    const seen = [...m.blue, ...m.red].filter((p) => inShot(shoot(p.at)));
    expect(inShot(shoot(m.blue.find((b) => b.n === s.answer)!.at), 0.03)).toBe(true);
    expect(inShot(shoot(m.blue.find((b) => b.n === s.carrier)!.at), 0.03)).toBe(true);
    expect(seen.length).toBeGreaterThanOrEqual(11);
    expect(seen.length).toBeLessThan(22);
    // 画面里进攻方向和标注一致：往前 10 米的点应该在标注的那一侧
    const [a, b] = [shoot(m.ball)!, shoot([m.ball[0] + 10, m.ball[1]])!];
    expect(Math.sign(b[0] - a[0])).toBe(s.cam!.sign);
    expect(a[1]).toBeLessThan(2 * HALF_H);
  });
});
