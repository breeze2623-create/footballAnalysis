import type { Survey, Verdict } from "./rule";

/** 教练说的话都在这里拼。数字全部来自判定规则，不手写。 */

const half = (x: number) => String(Math.round(x * 2) / 2);
export const metres = (x: number) => `${half(x)} 米`;
export const seconds = (x: number) => `${x.toFixed(1)} 秒`;

export const TASK =
  "下一场球，开场到 30 分钟，每次中卫拿球就找一找谁空着。记下 3 次：时间、是谁、对手后来怎么补。";

/** 公开追踪数据里，中卫拿球时空着的人都是谁（按帧）。见 docs/learning-framework.md 的数据 B。 */
export const WHO_IS_FREE = [
  { who: "边后卫和翼卫", share: 53 },
  { who: "另一名中卫", share: 34 },
  { who: "边前卫和边锋", share: 9 },
  { who: "中场", share: 4 },
];

export const CARD = {
  line: "空出来的人不会消失，只会换地方",
  see: [
    ["有时间", "对手来不及上抢"],
    ["传得到", "路线上没人挡"],
    ["能往前", "身前有空地"],
  ],
  why: "不算门将，两队都是 10 个人。红队在后面留 4 个人看 3 个前锋，前面就只剩 6 个人看 7 个，总有一个看不住。后卫也顶上去一对一，就轮到蓝队门将空着。",
  beat: "上抢时用身体挡住身后的传球，一个人防两个人；或者逼得够快，让持球人来不及找。",
};

/** 三个条件逐条说清楚，给空着的人用。 */
export function reasons(v: Verdict): { ok: boolean; name: string; fact: string }[] {
  return [
    { ok: v.hasTime, name: "有时间", fact: `对手离他 ${metres(v.marker.away)}` },
    { ok: v.reachable, name: "传得到", fact: v.blocker ? `红队 ${v.blocker} 号挡着` : "路线没人挡" },
    { ok: v.canAdvance, name: "能往前", fact: v.ahead ? `身前空 ${metres(v.ahead.away)}` : "身前没对手" },
  ];
}

export function whoFirst(v: Verdict): string {
  return `你选了 ${v.n} 号。球要飞 ${metres(v.pass)}，约 ${seconds(v.flight)}。红队 ${v.marker.n} 号离他 ${metres(v.marker.away)}，约 ${seconds(v.marker.arrive)}能到。谁先到？`;
}

export function afterRace(v: Verdict, right: boolean): string {
  const tail = v.marker.away >= 6 ? "所以他看着空，其实不空。" : "他一接球就被贴住，算不上空着。";
  return (right ? "对。" : `看清楚了吗？是红队 ${v.marker.n} 号先到。`) + tail;
}

/** 为什么这个人不算空着。 */
export function whyNot(v: Verdict, s: Survey): string {
  if (v.free) return `${v.n} 号确实没人管，传给他不算错，只是球往后走了。先往前找，前面${s.ahead.length ? "还有人空着" : "没有再往后找"}。`;
  if (!v.hasTime) {
    return v.marker.arrive < v.flight
      ? `${v.n} 号不算空着：球要飞 ${seconds(v.flight)}，红队 ${v.marker.n} 号 ${seconds(v.marker.arrive)}就能到。`
      : `${v.n} 号不算空着：球一到，红队 ${v.marker.n} 号也到了，他没时间抬头。`;
  }
  if (!v.reachable) return `${v.n} 号身边没人，但红队 ${v.blocker} 号挡在传球路线上，球到不了他脚下。`;
  return `${v.n} 号身前 ${metres(v.ahead!.away)}就有红队 ${v.ahead!.n} 号，接了球也走不动。`;
}

/** 答案公布以后，学员又点了一个人。 */
export const askedAbout = (n: number, answer: number, s: Survey) => (n === answer ? `${n} 号就是空着的那个，三个条件都满足。` : whyNot(s.all.get(n)!, s));

/** 学员讲了两次还没讲全，教练示范一遍。里面的判断由 test/coach.test.ts 对着场景 C 核对。 */
export const MODEL_ANSWER = "换我讲一遍：11 号本来看着 2 号，他去逼 4 号，2 号就空了，传球路线也没人挡。红队 3 号要是去补 2 号，7 号又没人管了。";

export type Finding = { key: string; label: string };

/** 学员当红队教练，每动一次人，说清楚现在谁空了。 */
export function rearranged(before: Survey, now: Survey, moved: number, target: number, redsBack: number): { say: string; found: Finding | null } {
  if (now.ahead.includes(target)) {
    const v = now.all.get(target)!;
    return { say: `${target} 号还空着，离他最近的是红队 ${v.marker.n} 号，还有 ${metres(v.marker.away)}。`, found: null };
  }
  const shut = before.ahead.includes(target) ? `${target} 号堵上了。` : "";
  if (now.ahead.length) {
    const fresh = now.ahead.find((n) => !before.ahead.includes(n)) ?? now.ahead[0];
    const left = before.all.get(fresh)?.marker.n === moved ? `原来离他最近的红队 ${moved} 号走了。` : `离他最近的对手还有 ${metres(now.all.get(fresh)!.marker.away)}。`;
    return { say: `${shut}可是 ${fresh} 号空了，${left}`, found: { key: `p${fresh}`, label: `${fresh} 号空了` } };
  }
  if (now.carrierLoose) {
    return { say: `${shut}前面的人都有人管，可是拿球的 4 号自己没人逼了，他可以带球往前走。`, found: { key: "self", label: "4 号自己没人逼" } };
  }
  if (now.keeper !== null) {
    const cost = redsBack <= 3 ? `代价是红队后场只剩 ${redsBack} 个人对 3 个前锋，身后全是空地。` : "球只能往回传。";
    return { say: `${shut}前面都堵住了，只剩门将没人管。${cost}`, found: { key: "keeper", label: "只剩门将没人管" } };
  }
  return { say: `${shut}谁都不空了。你让一个人同时挡住了两个人，这一招第 23 课会专门讲。`, found: { key: "none", label: "一个人挡住两个" } };
}
