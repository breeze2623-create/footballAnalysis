"use client";

import { useMemo, useState } from "react";
import { leadIn } from "@/lib/scenes";
import { type Confidence, CONFIDENCE_NAME } from "@/lib/store";
import { usePlay } from "@/lib/use-play";
import { SceneView } from "../scene-view";
import { Choices, Talk } from "../ui";

const CONFIDENCE = (Object.entries(CONFIDENCE_NAME) as [Confidence, string][]).map(([value, label]) => ({ value, label }));

/** 第 1 步：先猜。只记录，不判对错。 */
export function Guess({ done }: { done: (first: { pick: number; confidence: Confidence }) => void }) {
  const scene = useMemo(() => leadIn("A"), []);
  const { t, playing, replay } = usePlay(scene.freeze / scene.fps, { key: scene.id });
  const [pick, setPick] = useState<number | null>(null);
  return (
    <>
      <SceneView scene={scene} index={t * scene.fps} marks={{ picked: pick }} onPick={playing ? undefined : setPick} />
      <Talk
        lines={[
          playing
            ? { who: "coach", text: "看好了，3 秒后定格。" }
            : { who: "coach", text: "4 号拿球。如果你是他，下一脚传给谁？点一下那个人。" },
        ]}
      />
      <div className="dock">
        {pick === null ? (
          <button type="button" className="quiet" disabled={playing} onClick={replay}>
            再看一遍
          </button>
        ) : (
          <>
            <p className="ask">你选了 {pick} 号。有多确定？</p>
            <Choices label="有多确定" options={CONFIDENCE} onPick={(confidence) => done({ pick, confidence })} />
          </>
        )}
      </div>
    </>
  );
}
