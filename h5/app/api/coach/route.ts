import { getIdentity } from "../../../cursor/identity";
import { askPrompt, checkAsk, checkGrade, consult, findScene, gradePrompt, hasKey } from "@/lib/server/model";

/**
 * 大模型教练只给已登录的人用（应用设为私有或团队时才有登录身份）。
 * 公开链接的访客拿不到身份，前端会自动用规则版，别人也就刷不了这份 key 的额度。
 */
const WINDOW = 10 * 60_000;
const LIMIT = 40;
const calls = new Map<string, number[]>();

function allowed(who: string): boolean {
  const now = Date.now();
  const recent = (calls.get(who) ?? []).filter((t) => now - t < WINDOW);
  if (recent.length >= LIMIT) return false;
  calls.set(who, [...recent, now]);
  return true;
}

const reply = (body: unknown, status = 200) => Response.json(body, { status, headers: { "cache-control": "private, no-store" } });

async function caller(request: Request): Promise<string | null> {
  const me = await getIdentity(request);
  return me.verified && me.kind === "person" ? me.sub : null;
}

export async function GET(request: Request) {
  return reply({ model: hasKey() && (await caller(request)) !== null });
}

export async function POST(request: Request) {
  const who = await caller(request);
  if (!who) return reply({ error: "signin" }, 401);
  if (!hasKey()) return reply({ error: "no_model" }, 503);

  let body: { kind?: unknown; text?: unknown; scene?: unknown };
  try {
    body = await request.json();
  } catch {
    return reply({ error: "bad_json" }, 400);
  }
  const text = typeof body?.text === "string" ? body.text.trim() : "";
  if (!text || text.length > 640) return reply({ error: "bad_text" }, 400);
  if (body.kind !== "grade" && body.kind !== "ask") return reply({ error: "bad_kind" }, 400);
  const scene = body.kind === "ask" ? findScene(String(body.scene)) : null;
  if (body.kind === "ask" && !scene) return reply({ error: "bad_scene" }, 400);
  if (!allowed(who)) return reply({ error: "slow_down" }, 429);

  const answer = scene ? await consult(askPrompt(scene, text), (raw) => checkAsk(raw, scene)) : await consult(gradePrompt(text), checkGrade);
  return answer ? reply(answer) : reply({ error: "no_answer" }, 502);
}
