"use client";

import Link from "next/link";
import { useEffect, useRef } from "react";
import { type LessonState, patchLesson, update, useStore } from "@/lib/store";
import { Cross } from "../ui";
import { Explain } from "./explain";
import { Guess } from "./guess";
import { Practice } from "./practice";
import { Rearrange } from "./rearrange";
import { See } from "./see";
import { Take } from "./take";

const STEPS = ["先猜", "看见", "摆一摆", "变式练", "说给教练听", "带去看球"];

export function Lesson() {
  const state = useStore();
  const began = useRef(0);
  const step = state?.lesson.step;
  useEffect(() => {
    if (step === undefined) return;
    began.current = Date.now();
    if (step === 0) update((s) => (s.lesson.startedAt ? s : { ...s, lesson: { ...s.lesson, startedAt: new Date().toISOString() } }));
  }, [step]);
  if (!state) return <main className="stage" />;

  const { lesson } = state;
  const next = (p: Partial<LessonState> = {}) => {
    const ms = [...lesson.ms];
    ms[lesson.step] = (ms[lesson.step] ?? 0) + Date.now() - began.current;
    const to = Math.min(lesson.step + 1, STEPS.length - 1);
    patchLesson({ ...p, ms, step: to, doneAt: to === STEPS.length - 1 ? new Date().toISOString() : null });
  };
  const hint = () => update((s) => ({ ...s, lesson: { ...s.lesson, hints: s.lesson.hints + 1 } }));

  return (
    <main className="stage">
      <header className="bar">
        <b>谁空着</b>
        <span>
          {lesson.step + 1}/{STEPS.length} {STEPS[lesson.step]}
        </span>
        <Link href="/" aria-label="先学到这里">
          <Cross />
        </Link>
      </header>
      <div className="steps" role="progressbar" aria-label="课程进度" aria-valuemin={1} aria-valuemax={STEPS.length} aria-valuenow={lesson.step + 1}>
        {STEPS.map((s, i) => (
          <i key={s} data-on={i <= lesson.step} />
        ))}
      </div>
      {lesson.step === 0 && <Guess done={(first) => next({ first })} />}
      {lesson.step === 1 && <See first={lesson.first ?? { pick: 3, confidence: "guess" }} onHint={hint} done={() => next()} />}
      {lesson.step === 2 && <Rearrange onHint={hint} done={(r) => next(r)} />}
      {lesson.step === 3 && <Practice done={(practice) => next({ practice })} />}
      {lesson.step === 4 && <Explain done={(said) => next({ said })} />}
      {lesson.step === 5 && <Take tested={!!state.post} />}
    </main>
  );
}
