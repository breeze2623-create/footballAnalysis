"use client";

import { type PointerEvent, useMemo, useRef } from "react";
import { HALF_H, inShot, lens } from "@/lib/camera";
import { pitchLines } from "@/lib/pitch-lines";
import type { Moment, Scene, XY } from "@/lib/types";
import type { Marks } from "./board";
import { Arrow, Ball, COLOR, Marker } from "./marker";

const W = 1000;
const H = W * 2 * HALF_H;

/** 把折线切成足够短的小段，透视之后才不会歪。 */
const dense = (l: XY[]): XY[] =>
  l.flatMap((p, i) => {
    if (i === l.length - 1) return [p];
    const q = l[i + 1];
    const n = Math.max(1, Math.ceil(Math.hypot(q[0] - p[0], q[1] - p[1]) / 4));
    return Array.from({ length: n }, (_, k): XY => [p[0] + ((q[0] - p[0]) * k) / n, p[1] + ((q[1] - p[1]) * k) / n]);
  });

/** 转播视角：同一份坐标，用反推出来的主机位重新画一遍。画面外的人看不到。 */
export function Tv({ scene, moment, index, marks = {}, onPick, label }: { scene: Scene; moment: Moment; index: number; marks?: Marks; onPick?: (n: number) => void; label: string }) {
  const svg = useRef<SVGSVGElement>(null);
  const lines = useMemo(() => pitchLines(scene.pitch).map(dense), [scene.pitch]);
  const shoot = lens(scene.cam!, scene.pitch, index);
  const px = (p: XY): [number, number] | null => {
    const s = shoot(p);
    return s && [s[0] * W, s[1] * W];
  };
  const [L, B] = scene.pitch;
  const turf = dense([[-4, -4], [L + 4, -4], [L + 4, B + 5], [-4, B + 5], [-4, -4]]).map(px).filter((p) => p !== null);

  const size = (y: number) => 21 + 15 * Math.min(Math.max(y / H, 0), 1);
  const place = (at: XY) => {
    const s = shoot(at);
    if (!inShot(s, -0.02)) return null;
    const r = size(s![1] * W);
    return { x: s![0] * W, y: s![1] * W - r * 0.6, r };
  };
  const { free = [], picked, pass } = marks;
  const target = pass != null ? moment.blue.find((b) => b.n === pass) : null;
  const ball = px(moment.ball);
  const to = target && place(target.at);

  const down = (e: PointerEvent) => {
    if (!onPick) return;
    const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(svg.current!.getScreenCTM()!.inverse());
    const near = moment.blue
      .filter((b) => b.n !== moment.carrier)
      .map((b) => ({ n: b.n, at: place(b.at) }))
      .filter((b) => b.at)
      .map((b) => ({ n: b.n, d: Math.hypot(b.at!.x - p.x, b.at!.y - p.y) }))
      .sort((a, b) => a.d - b.d)[0];
    if (near && near.d < 90) onPick(near.n);
  };

  const people = [...moment.red.map((s) => ({ ...s, side: "red" as const })), ...moment.blue.map((s) => ({ ...s, side: "blue" as const }))]
    .map((s) => ({ ...s, p: place(s.at) }))
    .filter((s) => s.p)
    .sort((a, b) => a.p!.y - b.p!.y);

  return (
    <svg ref={svg} className="board" viewBox={`0 0 ${W} ${H}`} onPointerDown={down} aria-label={label} role="group">
      <rect width={W} height={H} fill="#cfd8cd" />
      <polygon points={turf.map((p) => p!.join(",")).join(" ")} fill={COLOR.grass} />
      <g fill="none" stroke={COLOR.line} strokeWidth={4}>
        {lines.map((l, i) => {
          const runs: string[][] = [[]];
          for (const p of l) {
            const q = px(p);
            if (q && Math.abs(q[0]) < W * 4 && Math.abs(q[1]) < W * 4) runs[runs.length - 1].push(q.join(","));
            else if (runs[runs.length - 1].length) runs.push([]);
          }
          return runs.filter((r) => r.length > 1).map((r, k) => <polyline key={`${i}-${k}`} points={r.join(" ")} />);
        })}
      </g>
      {ball && to && <Arrow from={ball} to={[to.x, to.y]} w={8} color={COLOR.ink} short={to.r * 1.9} />}
      {people.map((s) => (
        <Marker
          key={`${s.side}${s.n}`}
          side={s.side}
          n={s.n}
          x={s.p!.x}
          y={s.p!.y}
          r={s.p!.r}
          ring={s.side === "blue" && free.includes(s.n) ? "solid" : null}
          picked={s.side === "blue" && picked === s.n}
          onEnter={onPick && s.side === "blue" && s.n !== moment.carrier ? () => onPick(s.n) : undefined}
        />
      ))}
      {ball && <Ball x={ball[0] + 18} y={ball[1] + 2} r={9} />}
    </svg>
  );
}
