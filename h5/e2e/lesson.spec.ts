import { DRILLS, expect, test } from "./app";

test("从首页开始，六步上完一节课", async ({ app, page }) => {
  await app.open("/");
  await page.getByRole("link", { name: "跳过小测，直接上课" }).click();

  await test.step("先猜：选了远处的 3 号", async () => {
    await app.skip();
    await app.tap(3);
    await app.button("很确定").click();
  });

  await test.step("看见：谁先到，再数黄框里的人", async () => {
    await expect(app.coach()).toContainText("红队 7 号离他 12.5 米");
    await app.button("红队 7 号先到").click();
    await app.skip();
    await expect(app.coach()).toContainText("其实不空");
    await app.button("那谁空着").click();
    await app.button("蓝队 3 个").click();
    await app.button("红队 2 个").click();
    await expect(app.coach()).toContainText("多出来一个");
    await app.tap(6);
    await expect(app.coach()).toContainText("就是 6 号");
    await app.tap(2);
    await expect(app.coach()).toContainText("2 号不算空着");
    await app.button("换你来堵").click();
  });

  await test.step("摆一摆：堵一个，另一个就空了", async () => {
    await app.drag(9, 6, -2.6, 1.4);
    await expect(app.coach()).toContainText("5 号空了，原来离他最近的红队 9 号走了");
    await app.button("恢复原样").click();
    await app.drag(10, 6, 1.9, 1.2);
    await expect(app.coach()).toContainText("4 号自己没人逼了");
    await page.getByLabel("你发现的规律").fill("红队应该多跑动");
    await app.button("发送").click();
    await expect(app.coach()).toContainText("再补半句");
    await page.getByLabel("你发现的规律").fill("堵住一个，另一个就空了");
    await app.button("发送").click();
    await expect(page.getByRole("heading", { name: "识局卡" })).toBeVisible();
    await app.button("换新画面练").click();
  });

  await test.step("变式练：六个画面，第五个选了看着空的人", async () => {
    for (const [i, { right, wrong }] of DRILLS.entries()) {
      await expect(page.getByText(`第 ${i + 1}/6 个画面`)).toBeVisible();
      await app.skip();
      const pick = i === 4 ? wrong : right;
      await app.tap(pick);
      await app.button(`就是 ${pick} 号`).click();
      await expect(app.coach()).toContainText(i === 4 ? "13 号不算空着：球要飞 3.0 秒，红队 27 号 2.9 秒就能到。空着的是蓝队 27 号" : `对，就是 ${right} 号`);
      await app.button(i === 5 ? "讲给教练听" : "下一个画面").click();
    }
  });

  await test.step("说给教练听：先讲一半，补上以后满分", async () => {
    await app.skip();
    await page.getByLabel("讲给教练听").fill("11 号上去以后，2 号没人管了。");
    await app.button("讲完了").click();
    await expect(page.getByRole("heading", { name: "2 分" })).toBeVisible();
    await page.getByLabel("讲给教练听").fill("因为他本来看着 2 号。红队 3 号要是去补，7 号就空了");
    await app.button("补上").click();
    await expect(page.getByRole("heading", { name: "4 分" })).toBeVisible();
    await app.button("带去看球").click();
  });

  await expect(page.getByRole("heading", { name: "带去看球" })).toBeVisible();
  await page.goto("/me");
  await expect(page.getByText("5/6", { exact: true })).toBeVisible();
  await expect(page.getByText("4 分", { exact: true })).toBeVisible();
});

test("中途退出，回来接着上次那一步", async ({ app, page }) => {
  await app.open("/lesson", { step: 3 });
  await page.getByRole("link", { name: "先学到这里" }).click();
  await expect(page.getByText("学到第 4 步")).toBeVisible();
  await page.getByRole("link", { name: "接着上课" }).click();
  await expect(page.locator(".bar")).toContainText("4/6 变式练");
});

test("数错两次又点错两次，教练直接给答案，并记下要过提示", async ({ app, page }) => {
  await app.open("/lesson", { step: 1 });
  for (let i = 0; i < 2; i++) {
    await app.button("蓝队 4 个").click();
    await app.button("红队 3 个").click();
  }
  await expect(app.coach()).toContainText("3 个打 2 个");
  await app.tap(8);
  await expect(app.coach()).toContainText("他有人管");
  await app.tap(10);
  await expect(app.coach()).toContainText("是 6 号");
  expect(await page.evaluate(() => JSON.parse(localStorage.getItem("who-is-free.v1")!).lesson.hints)).toBe(1);
});

test("全场一对一：再把 3 号顶上去，只剩门将没人管", async ({ app }) => {
  await app.open("/lesson", { step: 2 });
  await app.drag(10, 6, 1.9, 1.2);
  await app.drag(11, 4, 3, 5);
  await expect(app.coach()).toContainText("2 号空了");
  await app.drag(3, 2, -2, 3);
  await expect(app.coach()).toContainText("只剩门将没人管。代价是红队后场只剩 3 个人对 3 个前锋");
});

test("讲不全也不卡住：教练示范一遍", async ({ app, page }) => {
  await app.open("/lesson", { step: 4 });
  await app.skip();
  await page.getByLabel("讲给教练听").fill("红队防得不好");
  await app.button("讲完了").click();
  await expect(page.getByRole("heading", { name: "0 分" })).toBeVisible();
  await app.button("不补了").click();
  await expect(app.coach()).toContainText("换我讲一遍");
  await expect(app.button("带去看球")).toBeVisible();
});
