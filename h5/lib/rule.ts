import type { Moment, Spot, XY } from "./types";

/**
 * “谁空着”的判定规则，和 docs/sample-lesson.md 的“判定规则”、tools/build_real_scenes.py 一致。
 * 只算地面传球。数值是起始值，还没有请教练对照真实画面校准。
 */
export const BALL_SPEED = 15;
export const RUN_SPEED = 7;
export const REACTION = 0.3;
const TIME_MIN = 0.5;
const LANE_MIN = 0.1;
const AHEAD_MIN = 8;
/** 比球落后不到 1 米也算平行。 */
const LEVEL = 1;
/** 离持球人这么远以内有对手，就算有人在逼他。 */
const PRESS = 8;

export const dist = (a: XY, b: XY) => Math.hypot(a[0] - b[0], a[1] - b[1]);

export type Verdict = {
  n: number;
  gk: boolean;
  /** 传球距离和球飞行时间。 */
  pass: number;
  flight: number;
  /** 离他最近的对手，以及那人赶到要多久。 */
  marker: { n: number; away: number; arrive: number };
  /** 能先碰到这脚传球的对手，没有就是 null。 */
  blocker: number | null;
  /** 身前左右各 45 度里最近的对手。 */
  ahead: { n: number; away: number } | null;
  hasTime: boolean;
  reachable: boolean;
  canAdvance: boolean;
  free: boolean;
  /** 球能往前走多少米，负数是往回传。 */
  gain: number;
};

function nearest(from: XY, among: Spot[]) {
  let best = among[0];
  for (const s of among) if (dist(s.at, from) < dist(best.at, from)) best = s;
  return { n: best.n, away: dist(best.at, from) };
}

function openAhead(from: XY, red: Spot[]) {
  const inCone = red.filter((r) => r.at[0] > from[0] && Math.abs(r.at[1] - from[1]) <= r.at[0] - from[0]);
  return inCone.length ? nearest(from, inCone) : null;
}

export function judge(m: Moment, n: number): Verdict {
  const me = m.blue.find((b) => b.n === n);
  if (!me) throw new Error(`没有蓝队 ${n} 号`);
  const pass = dist(m.ball, me.at);
  const flight = pass / BALL_SPEED;
  const near = nearest(me.at, m.red);
  const arrive = near.away / RUN_SPEED + REACTION;

  let worst = Infinity;
  let blocker: number | null = null;
  const steps = Math.max(Math.floor(pass), 2);
  for (let i = 1; i < steps; i++) {
    const f = i / steps;
    const q: XY = [m.ball[0] + (me.at[0] - m.ball[0]) * f, m.ball[1] + (me.at[1] - m.ball[1]) * f];
    const r = nearest(q, m.red);
    const late = r.away / RUN_SPEED + REACTION - f * flight;
    if (late < worst) {
      worst = late;
      blocker = r.n;
    }
  }

  const ahead = openAhead(me.at, m.red);
  const hasTime = arrive - flight >= TIME_MIN;
  const reachable = worst >= LANE_MIN;
  const canAdvance = !ahead || ahead.away >= AHEAD_MIN;
  return {
    n,
    gk: me.gk,
    pass,
    flight,
    marker: { ...near, arrive },
    blocker: reachable ? null : blocker,
    ahead,
    hasTime,
    reachable,
    canAdvance,
    free: hasTime && reachable && canAdvance,
    gain: me.at[0] - m.ball[0],
  };
}

export type Survey = {
  all: Map<number, Verdict>;
  /** 和球平行或更靠前、空着的队友。 */
  ahead: number[];
  /** 没人管，但传球路线被挡住的队友。 */
  screened: number[];
  /** 门将空着。 */
  keeper: number | null;
  /** 持球人自己没人逼，可以带球往前。 */
  carrierLoose: boolean;
  /** 先往前找，前面没有再看身后。 */
  answer: number[];
};

export function survey(m: Moment): Survey {
  const all = new Map(m.blue.filter((b) => b.n !== m.carrier).map((b) => [b.n, judge(m, b.n)]));
  const outfield = [...all.values()].filter((v) => !v.gk);
  const ahead = outfield.filter((v) => v.free && v.gain >= -LEVEL).map((v) => v.n);
  const behind = [...all.values()].filter((v) => v.free && !ahead.includes(v.n)).map((v) => v.n);
  const keeper = [...all.values()].find((v) => v.gk && v.free)?.n ?? null;
  const me = m.blue.find((b) => b.n === m.carrier)!;
  const front = openAhead(me.at, m.red);
  return {
    all,
    ahead,
    screened: outfield.filter((v) => v.hasTime && !v.reachable && v.gain >= -LEVEL).map((v) => v.n),
    keeper,
    carrierLoose: nearest(me.at, m.red).away >= PRESS && (!front || front.away >= AHEAD_MIN),
    answer: ahead.length ? ahead : behind,
  };
}
