"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const TABS = [
  ["/", "课程"],
  ["/watch", "陪看"],
  ["/me", "我的"],
] as const;

export function Nav() {
  const path = usePathname();
  return (
    <nav className="nav">
      {TABS.map(([href, name]) => (
        <Link key={href} href={href} aria-current={path === href ? "page" : undefined}>
          {name}
        </Link>
      ))}
    </nav>
  );
}
