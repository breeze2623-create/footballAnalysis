/**
 * “说给教练听”的规则版打分，只认场景 C 这一道题。
 * 对应 docs/sample-lesson.md 的 0–4 分评分表；接了大模型时由大模型打分，这里兜底。
 */
export type Point = "left" | "open" | "why" | "lane" | "next";
export type Grade = { score: number; hit: Point[]; ask: string | null };

export const POINT_LABEL: Record<Point, string> = {
  left: "11 号离开了",
  open: "2 号没人管",
  why: "前因后果",
  lane: "传球路线没挡住",
  next: "下一个空出来的人",
};

const DIGITS: Record<string, string> = { 十一: "11", 十: "10", 一: "1", 二: "2", 三: "3", 四: "4", 五: "5", 六: "6", 七: "7", 八: "8", 九: "9" };

export function normalise(text: string): string {
  return text
    .replace(/[０-９]/g, (d) => String.fromCharCode(d.charCodeAt(0) - 0xfee0))
    .replace(/\s+/g, "")
    .replace(/(十一|十|[一二三四五六七八九])号/g, (_, d: string) => `${DIGITS[d]}号`)
    .replace(/右(边)?(后卫|卫)/g, "2号")
    .replace(/右(边)?(前锋|锋)|右翼/g, "7号")
    .replace(/左(边)?(后卫|卫)/g, "3号")
    .replace(/左(边)?(前卫|前锋|锋|中场)/g, "11号")
    .replace(/(\d+)(?=[^\d号米秒分个人次对打.-])/g, "$1号");
}

const OPEN = "(空|没人|无人|没有人|漏|自由|没盯|不管|放掉)";
const any = (t: string, ...rs: RegExp[]) => rs.some((r) => r.test(t));

export function grade(raw: string): Grade {
  const t = normalise(raw);
  const watched = any(
    t,
    /11号[^。！？]{0,10}(看|盯|防|管|跟|负责)[^，。！？]{0,5}(?<!\d)2号/,
    /(?<!\d)2号[^。！？]{0,10}11号[^。！？]{0,5}(看|盯|防|管|负责)/,
    /(看|盯|防|管|跟)(着|住)?(?<!\d)2号[^。！？]{0,6}11号/,
  );
  const hit: Record<Point, boolean> = {
    left: any(t, /11号[^。！？]*?(逼|抢|上去|上来|跳|冲|压|走|离开|出来|出去|跑|过来|过去|去)/, /(看|盯|防|管)(着|住)?(?<!\d)2号的[^，。！？]{0,4}(走|去|离开|跑|上)/),
    open: any(
      t,
      new RegExp(`(?<!\\d)2号[^，。！？；]{0,12}${OPEN}`),
      /(空|漏|放)(出|了|掉|开|下)*[^，。！？]{0,4}(?<!\d)2号/,
      /(没人|无人|没有人)(去)?(管|看|盯|防|跟)[^，。！？]{0,4}(?<!\d)2号/,
    ),
    why: watched || any(t, /因为|所以|因此|导致|由于|造成|使得|于是/),
    lane: any(t, /路线|线路|传得到|传得过去|能传|没有?挡|没有?封|挡不住|来不及|赶不|正面/),
    next: any(
      t,
      new RegExp(`7号[^。！？]{0,10}(${OPEN.slice(1, -1)}|身后|机会)`),
      /(空|漏)(出|了|掉)*[^，。！？]{0,4}7号/,
      /(补|顶|上来|上去|出来)[^。！？]{0,16}(身后|背后|后面)[^。！？]{0,6}(空|没人|漏)/,
      new RegExp(`(补|顶)[^。！？]*?(?<!\\d)(?:[356789]|10)号[^，。！？]{0,8}${OPEN}`),
    ),
  };
  const both = hit.left && hit.open;
  const score = both && hit.why ? (hit.next ? 4 : 3) : both || (hit.open && (hit.why || hit.lane)) ? 2 : hit.left || hit.open || hit.lane ? 1 : 0;
  return { score, hit: (Object.keys(hit) as Point[]).filter((k) => hit[k]), ask: followUp(hit, score) };
}

function followUp(hit: Record<Point, boolean>, score: number): string | null {
  if (score === 0) return "先看画面说事：红队 11 号刚才去了哪里？";
  if (!hit.open) return "红队 11 号上来了。那他原来看着的人呢？";
  if (!hit.left) return "你说到了 2 号空着。本来是谁在看他？那个人去哪了？";
  if (!hit.why) return "两件事都说到了。再把它们连起来：因为什么，所以 2 号空了？";
  if (!hit.next) return "说得清楚。再往下想一步：红队要是派人去补 2 号，谁会空出来？";
  return null;
}

/** 摆一摆之后那句“你发现了什么规律”，有没有说到点子上。 */
export function getsThePattern(raw: string): boolean {
  const t = normalise(raw);
  return any(
    t,
    /(另|别的|别人|其他|又|新的?|总|还|下一个|再)[^。！？]{0,10}(空|漏|没人|洞|机会|出来)/,
    /(空|漏|洞)[^。！？]{0,8}(换|转|变|跑)[^。！？]{0,6}(地方|位置|人|到)/,
    /(换|转移)[^。！？]{0,4}(个|到)?[^。！？]{0,4}(地方|位置|别处|人)/,
    /顾此失彼|按下葫芦|拆东墙|补西墙|此消彼长|堵不完|堵不住|堵不过来|人不够|少(了)?一个|多(出)?一个|防不过来/,
  );
}
