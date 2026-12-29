import type { XY } from "./types";

const round = (v: number) => Math.round(v * 100) / 100;

const arc = (cx: number, cy: number, r: number, from: number, to: number, n = 32): XY[] =>
  Array.from({ length: n + 1 }, (_, i) => {
    const a = from + ((to - from) * i) / n;
    // 三角函数的末位小数在服务器和浏览器上不一样，取到厘米，避免两边画出来对不上
    return [round(cx + r * Math.cos(a)), round(cy + r * Math.sin(a))];
  });

/** 球场上的白线，每条是一串点。 */
export function pitchLines([L, W]: XY): XY[][] {
  const c = W / 2;
  const lines: XY[][] = [
    [[0, 0], [L, 0], [L, W], [0, W], [0, 0]],
    [[L / 2, 0], [L / 2, W]],
    arc(L / 2, c, 9.15, 0, 2 * Math.PI, 48),
  ];
  const bow = Math.acos(5.5 / 9.15);
  for (const far of [false, true]) {
    const x = (d: number) => (far ? L - d : d);
    const box = (depth: number, half: number): XY[] => [[x(0), c - half], [x(depth), c - half], [x(depth), c + half], [x(0), c + half]];
    lines.push(box(16.5, 20.16), box(5.5, 9.16));
    lines.push(far ? arc(x(11), c, 9.15, Math.PI - bow, Math.PI + bow, 16) : arc(x(11), c, 9.15, -bow, bow, 16));
  }
  return lines;
}
