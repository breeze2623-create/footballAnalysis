"use client";

import { momentAt } from "@/lib/scenes";
import type { Moment, Scene } from "@/lib/types";
import { Board, type Marks } from "./board";
import { Tv } from "./tv";

/** 核心场景显示固定范围；真实画面以球为准，往前多看一些。 */
export function spanOf(s: Scene): [number, number] {
  if (!s.match) return [2, 77];
  const from = Math.max(s.ball[s.freeze][0] - 17, -2);
  return [from, from + 63];
}

type Props = { scene: Scene; index: number; moment?: Moment; marks?: Marks; onPick?: (n: number) => void };

export function SceneView({ scene, index, moment, marks, onPick }: Props) {
  const m = moment ?? momentAt(scene, index);
  if (scene.view === "tv") {
    const right = scene.cam!.sign === 1;
    return (
      <div className="frame">
        <Tv scene={scene} moment={m} index={index} marks={marks} onPick={onPick} label="转播视角的比赛画面" />
        <p className="heading">{right ? "蓝队向右进攻 →" : "← 蓝队向左进攻"}</p>
      </div>
    );
  }
  return (
    <div className="frame">
      <Board moment={m} pitch={scene.pitch} span={spanOf(scene)} marks={marks} onPick={onPick} label="俯视战术板，蓝队向上进攻" />
    </div>
  );
}
