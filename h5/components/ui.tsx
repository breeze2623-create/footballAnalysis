"use client";

import { type ReactNode, useEffect, useRef } from "react";

export type Line = { who: "coach" | "me"; text: string };

export function Say({ who, text }: Line) {
  return (
    <p className={`say ${who}`}>
      <span className="sr">{who === "coach" ? "教练：" : "我："}</span>
      {text}
    </p>
  );
}

/** 教练和学员的对话。children 是夹在中间的卡片，tail 是卡片之后的追问。 */
export function Talk({ lines, tail = [], children }: { lines: Line[]; tail?: Line[]; children?: ReactNode }) {
  const box = useRef<HTMLDivElement>(null);
  const all = [...lines, ...tail];
  const last = all[all.length - 1]?.text;
  // 滚到最新一句：下面放得下就到底，放不下就先露出这一句的开头。操作区变高变矮时也重新对齐
  useEffect(() => {
    const el = box.current!;
    const show = (behavior: ScrollBehavior) => {
      const says = el.querySelectorAll<HTMLElement>(".say");
      el.scrollTo({ top: says.length ? says[says.length - 1].offsetTop - 12 : 0, behavior });
    };
    show("smooth");
    let height = el.clientHeight;
    const watch = new ResizeObserver(() => {
      if (el.clientHeight !== height) show("instant");
      height = el.clientHeight;
    });
    watch.observe(el);
    return () => watch.disconnect();
  }, [last, all.length]);
  return (
    <div className="talk" ref={box} aria-live="polite">
      {lines.map((l, i) => (
        <Say key={i} {...l} />
      ))}
      {children}
      {tail.map((l, i) => (
        <Say key={i} {...l} />
      ))}
    </div>
  );
}

export function Choices<T extends string | number>({ options, value, onPick, label }: { options: { value: T; label: string }[]; value?: T | null; onPick: (v: T) => void; label: string }) {
  return (
    <div className="choices" role="group" aria-label={label}>
      {options.map((o) => (
        <button key={o.value} type="button" aria-pressed={value === o.value} onClick={() => onPick(o.value)}>
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function Conditions({ items }: { items: { ok: boolean; name: string; fact: string }[] }) {
  return (
    <ul className="conds">
      {items.map((c) => (
        <li key={c.name} data-ok={c.ok}>
          <b>{c.name}</b>
          <span>{c.fact}</span>
        </li>
      ))}
    </ul>
  );
}

export function Cross() {
  return (
    <svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" aria-hidden>
      <path d="M6 6l12 12M18 6L6 18" />
    </svg>
  );
}
