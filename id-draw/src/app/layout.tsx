import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "楓之谷聖誕抽獎",
  description: "粉紅櫻花楓之谷風格的聖誕 ID 抽獎，填入參加者與獎項後抽出中獎名單。",
  icons: { icon: "/favicon.svg" },
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="zh-Hant">
      <head>
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link rel="preconnect" href="https://fonts.gstatic.com" crossOrigin="" />
        <link
          href="https://fonts.googleapis.com/css2?family=Noto+Sans+TC:wght@400;500;700;900&display=swap"
          rel="stylesheet"
        />
      </head>
      <body>{children}</body>
    </html>
  );
}
