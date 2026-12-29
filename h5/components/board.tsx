"use client";

import { type PointerEvent, useMemo, useRef, useState } from "react";
import { pitchLines } from "@/lib/pitch-lines";
import { dist } from "@/lib/rule";
import type { Moment, XY } from "@/lib/types";
import { Arrow, Ball, COLOR, Marker } from "./marker";

export type Marks = {
  /** 空着的人。 */
  free?: number[];
  /** 没人管，但传球路线被挡住的人。 */
  screened?: number[];
  picked?: number | null;
  /** 圈出一块区域：x 从、到，y 从、到。 */
  zone?: [number, number, number, number] | null;
  /** 画一条从球到这名蓝队球员的传球线。 */
  pass?: number | null;
  /** 红队某人跑动的虚线。 */
  runs?: { from: XY; to: XY }[];
  /** 只突出这些人，其他人变淡。 */
  focus?: { blue: number[]; red: number[] } | null;
};

export type BoardProps = {
  moment: Moment;
  pitch: XY;
  /** 竖屏里从下到上显示的范围，x 从多少到多少。 */
  span: [number, number];
  marks?: Marks;
  onPick?: (n: number) => void;
  /** 传了就能拖红队球员。 */
  onDrag?: (n: number, to: XY) => void;
  onDrop?: (n: number) => void;
  label: string;
};

const R = 1.95;
const SIDE = 2.4;

/** 俯视战术板。进攻方向朝上，蓝队左侧在屏幕左边。 */
export function Board({ moment, pitch, span, marks = {}, onPick, onDrag, onDrop, label }: BoardProps) {
  const svg = useRef<SVGSVGElement>(null);
  const [held, setHeld] = useState<{ n: number; dx: number; dy: number } | null>(null);
  const lines = useMemo(() => pitchLines(pitch), [pitch]);
  const [x0, x1] = span;
  const height = x1 - x0;
  const put = ([x, y]: XY): [number, number] => [y, x1 - x];
  const shown = (p: XY) => p[0] > x0 - R && p[0] < x1 + R;

  const point = (e: PointerEvent): XY => {
    const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(svg.current!.getScreenCTM()!.inverse());
    return [x1 - p.y, p.x];
  };
  const closest = (at: XY, among: Moment["blue"], reach: number) => {
    const near = among.filter((s) => shown(s.at)).sort((a, b) => dist(a.at, at) - dist(b.at, at))[0];
    return near && dist(near.at, at) <= reach ? near : null;
  };

  const down = (e: PointerEvent) => {
    const at = point(e);
    if (onDrag) {
      const s = closest(at, moment.red.filter((r) => !r.gk), 5.5);
      if (!s) return;
      svg.current!.setPointerCapture(e.pointerId);
      setHeld({ n: s.n, dx: s.at[0] - at[0], dy: s.at[1] - at[1] });
    } else if (onPick) {
      const s = closest(at, moment.blue.filter((b) => b.n !== moment.carrier), 7);
      if (s) onPick(s.n);
    }
  };
  const move = (e: PointerEvent) => {
    if (!held || !onDrag) return;
    const at = point(e);
    const clamp = (v: number, a: number, b: number) => Math.min(Math.max(v, a), b);
    onDrag(held.n, [clamp(at[0] + held.dx, Math.max(x0, 0) + 1, Math.min(x1, pitch[0]) - 1), clamp(at[1] + held.dy, 1, pitch[1] - 1)]);
  };
  const up = () => {
    if (held) onDrop?.(held.n);
    setHeld(null);
  };

  const { free = [], screened = [], picked, zone, pass, runs = [], focus } = marks;
  const target = pass != null ? moment.blue.find((b) => b.n === pass) : null;
  return (
    <svg
      ref={svg}
      className={`board${onDrag ? " drag" : ""}`}
      viewBox={`${-SIDE} 0 ${pitch[1] + SIDE * 2} ${height}`}
      onPointerDown={down}
      onPointerMove={move}
      onPointerUp={up}
      onPointerCancel={up}
      aria-label={label}
      role="group"
    >
      <rect x={-SIDE} width={pitch[1] + SIDE * 2} height={height} fill={COLOR.grass} />
      <g fill="none" stroke={COLOR.line} strokeWidth={0.4}>
        {lines.map((l, i) => (
          <polyline key={i} points={l.map((p) => put(p).join(",")).join(" ")} />
        ))}
      </g>
      {zone && (
        <rect
          x={zone[2]}
          y={x1 - zone[1]}
          width={zone[3] - zone[2]}
          height={zone[1] - zone[0]}
          rx={1.6}
          fill={COLOR.sun}
          fillOpacity={0.22}
          stroke={COLOR.sun}
          strokeWidth={0.5}
          strokeDasharray="1.8 1.2"
        />
      )}
      {runs.map((r, i) => (
        <Arrow key={i} from={put(r.from)} to={put(r.to)} w={0.6} color={COLOR.red} dashed short={R * 1.15} />
      ))}
      {target && <Arrow from={put(moment.ball)} to={put(target.at)} w={0.85} color={COLOR.ink} short={R * 1.95} />}
      {moment.red.filter((s) => shown(s.at)).map((s) => {
        const [x, y] = put(s.at);
        return <Marker key={`r${s.n}`} side="red" n={s.n} x={x} y={y} r={R} lifted={held?.n === s.n} faded={!!focus && !focus.red.includes(s.n)} />;
      })}
      {moment.blue.filter((s) => shown(s.at)).map((s) => {
        const [x, y] = put(s.at);
        return (
          <Marker
            key={`b${s.n}`}
            side="blue"
            n={s.n}
            x={x}
            y={y}
            r={R}
            ring={free.includes(s.n) ? "solid" : screened.includes(s.n) ? "dashed" : null}
            picked={picked === s.n}
            faded={!!focus && !focus.blue.includes(s.n)}
            onEnter={onPick && s.n !== moment.carrier ? () => onPick(s.n) : undefined}
          />
        );
      })}
      <Ball x={put(moment.ball)[0] + 1.6} y={put(moment.ball)[1] - 1.6} r={0.95} />
    </svg>
  );
}
