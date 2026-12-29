import { expect, test } from "./app";

test("课前、课后各做一套，再看前后对比和错题", async ({ app, page }) => {
  await app.open("/", { first: "a" });
  await app.quiz("pre", "a", { 0: "late", 2: "wrong", 6: "wrong", 8: "wrong" });
  await expect(page.getByText("先不告诉你答对几个")).toBeVisible();
  await app.open("/me");
  await expect(page.getByText("先不说对错")).toBeVisible();

  await app.quiz("post", "b", { 9: "wrong" });
  await expect(page.getByRole("heading", { name: "这次答对 9 个" })).toBeVisible();
  await page.getByRole("link", { name: "看前后对比" }).click();
  await expect(page.getByRole("heading", { name: "比课前多答对 3 个" })).toBeVisible();
  await expect(page.getByRole("row", { name: "合计" })).toHaveText("合计6/109/10");
  await expect(page.getByRole("row", { name: "俯视" })).toHaveText("俯视3/55/5");
  await expect(page.getByRole("row", { name: "转播画面" })).toHaveText("转播画面3/54/5");

  await app.button("回看答错的 5 个画面").click();
  await expect(app.coach()).toContainText("这题没来得及答。空着的是蓝队 17 号");
  for (let i = 0; i < 4; i++) await app.button("下一个").click();
  await app.button("看完了").click();
  await expect(page.getByRole("heading", { name: "三颗星" })).toBeVisible();
});

test("清空记录以后从头再来", async ({ app, page }) => {
  await app.open("/me", { step: 5 });
  page.on("dialog", (d) => d.accept());
  await app.button("清空记录").click();
  await expect(page.getByText("还没有记录")).toBeVisible();
});
