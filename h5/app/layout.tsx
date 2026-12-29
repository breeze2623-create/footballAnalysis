import type { Metadata, Viewport } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "谁空着 · 读懂比赛",
  description: "《读懂比赛》样课：中卫拿球时，10 秒内看出哪个队友空着。约 15 分钟。",
  appleWebApp: { title: "读懂比赛", capable: true },
  formatDetection: { telephone: false },
  // 只给自己和朋友用，不让搜索引擎收录
  robots: { index: false, follow: false },
};

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  viewportFit: "cover",
  themeColor: "#f7f8f5",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="zh-CN">
      <head>
        {/* 分享链接时的预览图。写成相对路径，发布平台会补上真实网址；用 metadata 写会变成 localhost */}
        <meta property="og:title" content="谁空着" />
        <meta property="og:image" content="/og.jpg" />
        <meta property="og:image:type" content="image/jpeg" />
        <meta property="og:image:width" content="1200" />
        <meta property="og:image:height" content="630" />
        <meta name="twitter:card" content="summary_large_image" />
      </head>
      <body>{children}</body>
    </html>
  );
}
