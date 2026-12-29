import core from "@/data/core-scenes.json";
import real from "@/data/real-scenes.json";
import type { Moment, Scene, Track, XY } from "./types";

type Spots = Record<string, number[]>;
type CoreScene = { title: string; carrier: number; answer: number; blue: Spots; red: Spots };
export type CoreId = "A" | "B" | "C" | "D";

const CORE = core.scenes as unknown as Record<CoreId, CoreScene>;
const FPS = 10;

export const lerp = (a: XY, b: XY, t: number): XY => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
const ease = (t: number) => (t < 0.5 ? 2 * t * t : 1 - (2 - 2 * t) ** 2 / 2);
const spot = (s: Spots, n: number | string) => s[String(n)] as XY;

/** 轨迹上任意时刻的位置，i 可以是小数。 */
export function along(path: XY[], i: number): XY {
  const k = Math.min(Math.max(i, 0), path.length - 1);
  const a = Math.floor(k);
  return a + 1 < path.length ? lerp(path[a], path[a + 1], k - a) : path[a];
}

export function momentAt(s: Scene, i: number): Moment {
  const spots = (t: Track[]) => t.map((p) => ({ n: p.n, gk: !!p.gk, at: along(p.p, i) }));
  return { carrier: s.carrier, ball: along(s.ball, i), blue: spots(s.blue), red: spots(s.red) };
}

export const frozen = (s: Scene) => momentAt(s, s.freeze);

/** 由起止站位补出中间的跑动。pass 是球从谁脚下传给持球人，以及出球和到达的时刻（秒）。 */
function tween(
  id: string,
  from: { blue: Spots; red: Spots },
  to: CoreScene,
  seconds: number,
  pass?: { from: number; leave: number; arrive: number },
): Scene {
  const count = Math.round(seconds * FPS);
  const tracks = (a: Spots, b: Spots): Track[] =>
    Object.keys(b).map((n) => ({
      n: Number(n),
      gk: n === "1",
      p: Array.from({ length: count + 1 }, (_, i) => lerp(spot(a, n), spot(b, n), ease(i / count))),
    }));
  const blue = tracks(from.blue, to.blue);
  const feet = (n: number, i: number) => blue.find((b) => b.n === n)!.p[i];
  const ball = Array.from({ length: count + 1 }, (_, i): XY => {
    const t = i / FPS;
    if (!pass || t >= pass.arrive) return feet(to.carrier, i);
    if (t <= pass.leave) return feet(pass.from, i);
    return lerp(feet(pass.from, Math.round(pass.leave * FPS)), feet(to.carrier, Math.round(pass.arrive * FPS)), (t - pass.leave) / (pass.arrive - pass.leave));
  });
  return { id, view: "top", pitch: core.pitch as XY, fps: FPS, freeze: count, carrier: to.carrier, answer: to.answer, ball, blue, red: tracks(from.red, to.red) };
}

const PASS = { from: core.start.carrier, leave: 0.8, arrive: 2.1 };
const START = core.start as unknown as { blue: Spots; red: Spots };

/** 从 5 号传给 4 号开始播，3 秒后停在这个场景。 */
export const leadIn = (id: CoreId) => tween(id, START, CORE[id], 3, PASS);

/** 从场景 A 变到另一个核心场景，用来回看红队怎么补。 */
export const change = (id: CoreId) => tween(id, CORE.A, CORE[id], 2);

const SWAP: Record<"blue" | "red", Record<number, number>> = {
  blue: { 2: 3, 3: 2, 4: 5, 5: 4, 8: 10, 10: 8, 7: 11, 11: 7 },
  red: { 2: 3, 3: 2, 4: 5, 5: 4, 6: 8, 8: 6, 7: 11, 11: 7, 9: 10, 10: 9 },
};

/** 左右镜像。左右对应的位置互换号码，这样左后卫还是 3 号。 */
export function mirror(s: Scene): Scene {
  const width = s.pitch[1];
  const flip = (p: XY[]) => p.map(([x, y]): XY => [x, width - y]);
  const swap = (side: "blue" | "red", n: number) => SWAP[side][n] ?? n;
  const side = (k: "blue" | "red") => s[k].map((t) => ({ ...t, n: swap(k, t.n), p: flip(t.p) }));
  return {
    ...s,
    id: `${s.id}-mirror`,
    carrier: swap("blue", s.carrier),
    answer: swap("blue", s.answer),
    ball: flip(s.ball),
    blue: side("blue"),
    red: side("red"),
  };
}

type RealScene = Omit<Scene, "fps"> & { use: "form-a" | "form-b" | "practice" };
const REAL = real.scenes as unknown as RealScene[];
export const realScenes = (use: RealScene["use"]): Scene[] => REAL.filter((s) => s.use === use).map((s) => ({ ...s, fps: real.fps }));

export type Form = "a" | "b";
/** 小测的一套题：先 5 个俯视，再 5 个转播视角。 */
export const quizForm = (f: Form) => realScenes(`form-${f}`);
