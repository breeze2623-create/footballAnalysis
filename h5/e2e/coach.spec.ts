import type { Page } from "@playwright/test";
import { expect, test } from "./app";

/** 假装服务器接了大模型。answer 返回 null 表示模型出错。 */
async function withModel(page: Page, answer: (b: { kind: string; scene?: string; text: string }) => object | null) {
  await page.route("**/api/coach", async (route) => {
    if (route.request().method() === "GET") return route.fulfill({ json: { model: true } });
    const a = answer(route.request().postDataJSON());
    return a ? route.fulfill({ json: a }) : route.fulfill({ status: 502, json: { error: "no_answer" } });
  });
}

test("没接大模型时，不出现打字问教练，也不说会上传", async ({ app, page }) => {
  await app.open("/lesson", { step: 1 });
  await app.button("直接告诉我").click();
  await expect(page.getByText("点别人，看他为什么不算空着")).toBeVisible();
  await expect(app.button("打字问教练")).toHaveCount(0);
  await app.open("/me");
  await expect(page.getByText("什么都不会上传")).toBeVisible();
});

test("接了大模型：打字问教练，写明话会发给谁", async ({ app, page }) => {
  const seen: object[] = [];
  await withModel(page, (b) => (seen.push(b), { say: "9 号离球 42 米，红队 4 号就在他身边。" }));
  await app.open("/lesson", { step: 1 });
  await app.button("直接告诉我").click();
  await app.button("打字问教练").click();
  await expect(page.getByText("你写的话会发给 DeepSeek 来回答")).toBeVisible();
  await page.getByLabel("问教练").fill("为什么不传给 9 号？");
  await app.button("发送").click();
  await expect(app.coach()).toHaveText(/9 号离球 42 米/);
  expect(seen).toEqual([{ kind: "ask", scene: "A", text: "为什么不传给 9 号？" }]);
});

test("网络卡住也不会一直等：5 秒后改用规则版", async ({ app, page }) => {
  await page.route("**/api/coach", () => {});
  await app.open("/lesson", { step: 4 });
  await app.skip();
  await page.getByLabel("讲给教练听").fill("11 号走了，2 号空了");
  await app.button("讲完了").click();
  await expect(page.getByRole("heading", { name: "2 分" })).toBeVisible({ timeout: 8000 });
});

test("大模型打分：显示它的追问；出错时退回规则版", async ({ app, page }) => {
  let ok = true;
  await withModel(page, () => (ok ? { score: 2, hit: ["left", "open"], say: "11 号去逼谁了？" } : null));
  await app.open("/lesson", { step: 4 });
  await app.skip();
  await page.getByLabel("讲给教练听").fill("11 号走了，2 号空了");
  await app.button("讲完了").click();
  await expect(app.coach()).toContainText("11 号去逼谁了？");
  ok = false;
  await page.getByLabel("讲给教练听").fill("因为 11 号去逼 4 号，3 号来补的话 7 号就空了");
  await app.button("补上").click();
  await expect(page.getByRole("heading", { name: "4 分" })).toBeVisible();
});
