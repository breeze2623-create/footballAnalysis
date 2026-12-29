import { expect, type Page, test as base } from "@playwright/test";
import real from "../data/real-scenes.json" with { type: "json" };

/** 装上可以快进的时钟：动画和倒计时不用真等。页面报错就算测试失败。 */
export const test = base.extend<{ app: App }>({
  app: async ({ page }, use) => {
    const errors: string[] = [];
    page.on("pageerror", (e) => errors.push(String(e)));
    page.on("console", (m) => m.type() === "error" && !m.location().url.includes("/api/coach") && errors.push(m.text()));
    await page.clock.install();
    await use(new App(page));
    expect(errors).toEqual([]);
  },
});

export { expect };

const FRESH = { step: 0, startedAt: "2026-12-29T00:00:00Z", doneAt: null, ms: [], hints: 0, first: { pick: 6, confidence: "sure" }, found: [], pattern: "", practice: [], said: null };
/** 变式练六个画面的答案，和一个错误选项。 */
export const DRILLS = [
  { right: 4, wrong: 6 },
  { right: 3, wrong: 6 },
  { right: 62, wrong: 3 },
  { right: 15, wrong: 14 },
  { right: 27, wrong: 13 },
  { right: 20, wrong: 23 },
];

export class App {
  constructor(readonly page: Page) {}

  /** 跳到课里的某一步（0 起），或者写入别的本机记录。 */
  async open(path: string, saved?: { step?: number } & Record<string, unknown>) {
    if (saved) {
      const { step, ...rest } = saved;
      const state = { first: "a", ...(step === undefined ? {} : { lesson: { ...FRESH, step } }), ...rest };
      await this.page.goto("/icon.svg");
      await this.page.evaluate((s) => localStorage.setItem("who-is-free.v1", s), JSON.stringify(state));
    }
    await this.page.goto(path);
  }

  /** 等画面开始播，再快进到定格。 */
  async skip(ms = 6000) {
    await this.page.evaluate(() => new Promise((ok) => requestAnimationFrame(() => requestAnimationFrame(ok))));
    await this.page.clock.fastForward(ms);
  }

  coach = () => this.page.locator(".say.coach").last();
  button = (name: string | RegExp) => this.page.getByRole("button", { name });
  blue = (n: number) => this.page.locator(`.board [aria-label^="蓝队 ${n} 号"]`);
  red = (n: number) => this.page.locator(`.board [aria-label="红队 ${n} 号"]`);

  async tap(n: number) {
    const box = (await this.blue(n).boundingBox())!;
    await this.page.mouse.click(box.x + box.width / 2, box.y + box.height / 2);
  }

  /** 把红队球员拖到蓝队某人身边，dx、dy 是再偏多少米（右、上为正）。 */
  async drag(red: number, near: number, dx = 0, dy = 0) {
    const [from, to, board] = await Promise.all([this.red(red).boundingBox(), this.blue(near).boundingBox(), this.page.locator(".board").boundingBox()]);
    const metre = Math.min(board!.width / 72.8, board!.height / 75);
    const mid = (b: { x: number; y: number; width: number; height: number }) => [b.x + b.width / 2, b.y + b.height / 2] as const;
    await this.page.mouse.move(...mid(from!));
    await this.page.mouse.down();
    await this.page.mouse.move(mid(to!)[0] + dx * metre, mid(to!)[1] - dy * metre, { steps: 8 });
    await this.page.mouse.up();
  }

  /** 做完一套小测；wrong 里列出第几题故意选错，late 是不作答等到时间到。 */
  async quiz(phase: "pre" | "post", form: "a" | "b", off: Record<number, "wrong" | "late"> = {}) {
    await this.open(`/quiz/${phase}`);
    await this.button("开始").click();
    for (const [i, s] of real.scenes.filter((x) => x.use === `form-${form}`).entries()) {
      await expect(this.page.locator(".bar")).toContainText(`${i + 1}/10`);
      await this.skip();
      await expect(this.page.getByText("点一下他")).toBeVisible();
      if (off[i] === "late") {
        await this.skip(10_100);
        await expect(this.page.getByText("时间到")).toBeVisible();
        await this.skip(1000);
        continue;
      }
      const shown = await this.page.locator('.board [role="button"]').evaluateAll((all) => all.map((e) => Number(e.getAttribute("aria-label")!.match(/\d+/)![0])));
      const pick = off[i] === "wrong" ? shown.find((n) => n !== s.answer)! : s.answer;
      await this.blue(pick).focus();
      await this.page.keyboard.press("Enter");
      await this.button(`就是 ${pick} 号`).click();
    }
  }
}
