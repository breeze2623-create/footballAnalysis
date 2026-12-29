"use client";

import { useEffect, useState } from "react";
import { grade, type Point } from "./grade";

/**
 * 教练有两种：接了大模型且访问者已登录时走 /api/coach，其他情况用本地规则。
 * 大模型出错、超时或引用了画面里没有的人，都会退回规则版，课不会卡住。
 */
export type Verdict = { score: number; hit: Point[]; say: string | null; by: "model" | "rules" };

async function check(): Promise<boolean> {
  try {
    const r = await fetch("/api/coach", { cache: "no-store", signal: AbortSignal.timeout(5_000) });
    return r.ok && ((await r.json()) as { model?: boolean }).model === true;
  } catch {
    return false;
  }
}
let ready: Promise<boolean> | null = null;
const modelReady = () => (ready ??= check());

export function useModel(): boolean {
  const [on, setOn] = useState(false);
  useEffect(() => void modelReady().then(setOn), []);
  return on;
}

/** 学员的话要离开这台手机，用之前写明。 */
export const SENT_TO = "你写的话会发给 DeepSeek 来回答";

async function call<T>(body: unknown): Promise<T | null> {
  try {
    const r = await fetch("/api/coach", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(body),
      signal: AbortSignal.timeout(20_000),
    });
    return r.ok ? ((await r.json()) as T) : null;
  } catch {
    return null;
  }
}

export async function gradeSaid(text: string): Promise<Verdict> {
  if (await modelReady()) {
    const r = await call<{ score: number; hit: Point[]; say: string }>({ kind: "grade", text });
    if (r) return { ...r, by: "model" };
  }
  const g = grade(text);
  return { score: g.score, hit: g.hit, say: g.ask, by: "rules" };
}

export async function askCoach(scene: string, text: string): Promise<string> {
  const r = await call<{ say: string }>({ kind: "ask", scene, text });
  return r?.say ?? "这个问题我现在答不上来。先看画面：谁有时间、传得到、又能往前？";
}
