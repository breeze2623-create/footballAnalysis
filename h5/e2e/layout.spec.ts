import type { Locator } from "@playwright/test";
import { type App, DRILLS, expect, test } from "./app";

/** 教练最新一句的开头、战术板和主按钮都要在屏幕里，页面不能横向滚动。 */
async function fits(app: App, ...must: Locator[]) {
  const { width, height } = app.page.viewportSize()!;
  await expect(async () => {
    const talk = (await app.page.locator(".talk").boundingBox())!;
    const say = (await app.coach().boundingBox())!;
    expect(say.y).toBeGreaterThanOrEqual(talk.y - 1);
    expect(say.y + Math.min(say.height, 48)).toBeLessThanOrEqual(talk.y + talk.height + 1);
    for (const l of [app.page.locator(".board"), ...must]) {
      const b = (await l.boundingBox())!;
      expect(b.y).toBeGreaterThanOrEqual(0);
      expect(b.y + b.height).toBeLessThanOrEqual(height + 1);
    }
    expect(await app.page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
  }).toPass({ timeout: 4000 });
}

test("每一步都一屏放得下", async ({ app, page }) => {
  await app.open("/lesson", { step: 0 });
  await app.skip();
  await app.tap(3);
  await fits(app, app.button("很确定"));
  await app.button("很确定").click();
  await fits(app, app.button("球先到"));
  await app.button("球先到").click();
  await app.skip();
  await app.button("那谁空着").click();
  await fits(app, app.button("红队 2 个"), app.button("直接告诉我"));
  await app.button("直接告诉我").click();
  await fits(app, app.button("换你来堵"));
  await app.button("换你来堵").click();

  await app.drag(9, 6, -2.6, 1.4);
  await fits(app, app.button("恢复原样"));
  await app.button("恢复原样").click();
  await app.drag(10, 6, 1.9, 1.2);
  await fits(app, page.getByLabel("你发现的规律"));

  await app.open("/lesson", { step: 3 });
  for (const [i, { wrong }] of DRILLS.entries()) {
    await app.skip();
    await fits(app, app.button("先点一名蓝队球员"));
    await app.tap(wrong);
    await app.button(`就是 ${wrong} 号`).click();
    const next = app.button(i === 5 ? "讲给教练听" : "下一个画面");
    await fits(app, next);
    await next.click();
  }

  await app.skip();
  await fits(app, app.button("讲完了"));
  await page.getByLabel("讲给教练听").fill("11 号上去以后，2 号没人管了。");
  await app.button("讲完了").click();
  await expect(page.getByRole("heading", { name: "2 分" })).toBeVisible();
  await fits(app, app.button("补上"), app.button("不补了"));
  await app.button("不补了").click();
  await fits(app, app.button("带去看球"));
});
