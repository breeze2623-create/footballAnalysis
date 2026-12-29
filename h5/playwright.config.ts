import { defineConfig, devices } from "@playwright/test";

const url = "http://127.0.0.1:3100";

export default defineConfig({
  testDir: "e2e",
  outputDir: "test-results",
  fullyParallel: true,
  reporter: "list",
  use: { baseURL: url, locale: "zh-CN", trace: "retain-on-failure" },
  projects: [
    { name: "android", use: { ...devices["Pixel 7"] } },
    { name: "iphone", use: { ...devices["iPhone 13"] } },
    // iPhone SE 用 Safari 打开，地址栏和工具栏都在的时候
    { name: "short-screen", testMatch: /layout/, use: { ...devices["iPhone SE"], viewport: { width: 375, height: 553 } } },
  ],
  webServer: { command: "npm run build && npx next start -p 3100 -H 127.0.0.1", url, reuseExistingServer: true, timeout: 120_000 },
});
