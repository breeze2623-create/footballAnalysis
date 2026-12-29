import { expect, test } from "./app";

test("陪看：计时、对时、记三次，关掉再打开还在", async ({ app, page }) => {
  await app.open("/watch");
  await expect(app.button("边后卫")).toBeDisabled();
  await app.button("开球了").click();
  await page.clock.fastForward("12:00");
  await expect(page.locator(".clock")).toHaveText("12:00");
  await app.button("快 1 分").click();
  await expect(page.locator(".clock")).toHaveText("13:00");

  await app.button("边后卫").click();
  await page.getByLabel("对手后来怎么补的").fill("边前卫退回去盯他");
  await app.button("另一名中卫").click();
  await page.getByLabel("对手后来怎么补的").fill("9 号去逼他");
  await app.button("门将").click();
  await expect(page.getByRole("heading", { name: "记够 3 次了：边后卫 1 次，另一名中卫 1 次，门将 1 次" })).toBeVisible();

  await page.reload();
  await expect(page.locator(".notes li")).toHaveCount(3);
  await expect(page.locator(".clock")).toHaveText(/^13:0\d$/);
  await app.open("/me");
  await expect(page.locator('.ticks li[data-ok="true"]')).toHaveText(/用得上/);
});
