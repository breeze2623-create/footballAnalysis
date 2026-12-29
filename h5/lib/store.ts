"use client";

import { useSyncExternalStore } from "react";
import type { Form } from "./scenes";

/** 学习记录只存在这台手机的浏览器里，不上传。 */

export type Confidence = "sure" | "maybe" | "guess";
export const CONFIDENCE_NAME: Record<Confidence, string> = { sure: "很确定", maybe: "有点把握", guess: "猜的" };
export type QuizItem = { id: string; view: "top" | "tv"; pick: number | null; ok: boolean; ms: number };
export type QuizResult = { form: Form; at: string; items: QuizItem[] };
export type LessonState = {
  step: number;
  startedAt: string | null;
  doneAt: string | null;
  /** 每一步用了多少毫秒。 */
  ms: number[];
  hints: number;
  first: { pick: number; confidence: Confidence } | null;
  found: string[];
  pattern: string;
  practice: { id: string; pick: number; ok: boolean }[];
  said: { text: string; score: number } | null;
};
export type Note = { id: string; sec: number; who: string; why: string };
export type WatchState = { offset: number; startedAt: number | null; notes: Note[] };

export type State = {
  /** 先做哪套题随机分配，这样两套题难度有差别也不影响前后对比。 */
  first: Form | null;
  pre: QuizResult | null;
  post: QuizResult | null;
  lesson: LessonState;
  watch: WatchState;
};

export const EMPTY: State = {
  first: null,
  pre: null,
  post: null,
  lesson: { step: 0, startedAt: null, doneAt: null, ms: [], hints: 0, first: null, found: [], pattern: "", practice: [], said: null },
  watch: { offset: 0, startedAt: null, notes: [] },
};

const KEY = "who-is-free.v1";
let state: State | null = null;
const listeners = new Set<() => void>();

function read(): State {
  if (state) return state;
  try {
    const saved = JSON.parse(localStorage.getItem(KEY) ?? "null") as Partial<State> | null;
    state = saved ? { ...EMPTY, ...saved, lesson: { ...EMPTY.lesson, ...saved.lesson }, watch: { ...EMPTY.watch, ...saved.watch } } : EMPTY;
  } catch {
    state = EMPTY;
  }
  return state;
}

export function update(change: (s: State) => State) {
  state = change(read());
  try {
    localStorage.setItem(KEY, JSON.stringify(state));
  } catch {
    // 无痕模式或存储已满：这次还能接着用，只是关掉页面后不会保留
  }
  listeners.forEach((f) => f());
}

export const reset = () => update(() => EMPTY);

function subscribe(f: () => void) {
  listeners.add(f);
  return () => listeners.delete(f);
}

/** 服务端渲染和第一次绘制时返回 null，读到本机记录后才有值。 */
export function useStore(): State | null {
  return useSyncExternalStore(subscribe, read, () => null);
}

/** 这次该用哪套题；第一次用到时随机定下来。 */
export function formFor(phase: "pre" | "post"): Form {
  if (!read().first) update((s) => ({ ...s, first: Math.random() < 0.5 ? "a" : "b" }));
  const first = read().first!;
  return phase === "pre" ? first : first === "a" ? "b" : "a";
}

export const patchLesson = (p: Partial<LessonState>) => update((s) => ({ ...s, lesson: { ...s.lesson, ...p } }));

export const score = (q: QuizResult | null, view?: "top" | "tv") => {
  const items = (q?.items ?? []).filter((i) => !view || i.view === view);
  return { right: items.filter((i) => i.ok).length, of: items.length };
};
