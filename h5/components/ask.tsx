"use client";

import { useState } from "react";
import { askCoach, SENT_TO, useModel } from "@/lib/ask-coach";
import type { Line } from "./ui";

/** 答案公布以后的追问。点人追问随时能用；打字问要接了大模型才出现。 */
export function Ask({ scene, onTalk }: { scene: string; onTalk: (change: (old: Line[]) => Line[]) => void }) {
  const model = useModel();
  const [open, setOpen] = useState(false);
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);

  const send = async () => {
    const wait: Line = { who: "coach", text: "我看看……" };
    const asked = text.trim();
    setText("");
    setBusy(true);
    onTalk((old) => [...old, { who: "me", text: asked }, wait]);
    const say = await askCoach(scene, asked);
    onTalk((old) => old.map((l) => (l === wait ? { who: "coach", text: say } : l)));
    setBusy(false);
  };

  if (!open) {
    return (
      <div className="foot">
        <p className="tally">点别人，看他为什么不算空着</p>
        {model && (
          <button type="button" className="quiet" onClick={() => setOpen(true)}>
            打字问教练
          </button>
        )}
      </div>
    );
  }
  return (
    <>
      <form
        className="write"
        onSubmit={(e) => {
          e.preventDefault();
          if (text.trim() && !busy) void send();
        }}
      >
        <input value={text} onChange={(e) => setText(e.target.value)} placeholder="比如：为什么不直接传给 9 号？" aria-label="问教练" enterKeyHint="send" maxLength={200} autoFocus />
        <button type="submit" disabled={!text.trim() || busy}>
          发送
        </button>
      </form>
      <p className="tally">{SENT_TO}</p>
    </>
  );
}
