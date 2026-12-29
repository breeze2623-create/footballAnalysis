"use client";

import { useCallback, useEffect, useRef, useState } from "react";

/** 播一段固定时长的动画，返回当前秒数。换 key 会从头播。 */
export function usePlay(duration: number, opts: { key: string; auto?: boolean; onEnd?: () => void }) {
  const { key, auto = true, onEnd } = opts;
  const [run, setRun] = useState({ key, n: auto ? 1 : 0 });
  const [t, setT] = useState(auto ? 0 : duration);
  const end = useRef(onEnd);
  useEffect(() => {
    end.current = onEnd;
  });

  if (run.key !== key) {
    setRun({ key, n: auto ? run.n + 1 : run.n });
    setT(auto ? 0 : duration);
  }

  useEffect(() => {
    if (run.n === 0) return;
    let frame = 0;
    let start: number | null = null;
    const tick = (now: number) => {
      start ??= now;
      const s = Math.min((now - start) / 1000, duration);
      setT(s);
      if (s < duration) frame = requestAnimationFrame(tick);
      else end.current?.();
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
    // 只在 run 变了才重播：key 和时长在同一次渲染里一起变
  }, [run]);

  const replay = useCallback(() => {
    setT(0);
    setRun((r) => ({ ...r, n: r.n + 1 }));
  }, []);
  return { t, playing: t < duration, replay };
}
