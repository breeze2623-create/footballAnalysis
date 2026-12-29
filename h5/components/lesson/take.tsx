"use client";

import Link from "next/link";
import { TASK, WHO_IS_FREE } from "@/lib/coach";

/** 第 6 步：带去看球。 */
export function Take({ tested }: { tested: boolean }) {
  return (
    <>
      <div className="scroll">
        <h1>带去看球</h1>
        <p className="lead">{TASK}</p>
        <section className="card">
          <h2>真实比赛里，多往哪看</h2>
          <p className="soft">中卫拿球时，空着的人是谁：</p>
          <ul className="bars">
            {WHO_IS_FREE.map((w) => (
              <li key={w.who}>
                <span>{w.who}</span>
                <i style={{ width: `${w.share}%` }} />
                <b>{w.share}%</b>
              </li>
            ))}
          </ul>
          <p className="note">20 场澳超（2024/25）公开追踪数据，按画面帧统计。</p>
        </section>
      </div>
      <div className="dock">
        {tested ? (
          <Link className="go" href="/me">
            看学习记录
          </Link>
        ) : (
          <Link className="go" href="/quiz/post">
            趁热做课后小测
          </Link>
        )}
        <Link className="quiet" href="/watch">
          打开陪看
        </Link>
      </div>
    </>
  );
}
