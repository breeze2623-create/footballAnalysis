/** 单位米。x 朝进攻方向增大，y 从持球方左侧边线往右数。 */
export type XY = [number, number];

export type Side = "blue" | "red";

/** 一名球员的跑动轨迹，每个采样点一个位置。 */
export type Track = { n: number; gk?: boolean; p: XY[] };

/** 转播主机位：位置固定，每个采样点有自己的摇摆、俯仰和焦距。 */
export type Camera = {
  pos: [number, number, number];
  /** 1 表示持球方在画面里向右进攻，-1 表示向左。 */
  sign: 1 | -1;
  pan: number[];
  tilt: number[];
  zoom: number[];
};

export type Scene = {
  id: string;
  view: "top" | "tv";
  pitch: XY;
  /** 每秒采样点数。 */
  fps: number;
  /** 定格在第几个采样点。 */
  freeze: number;
  carrier: number;
  answer: number;
  kind?: "fullback" | "centreback" | "wide" | "midfield" | "keeper";
  ball: XY[];
  blue: Track[];
  red: Track[];
  cam?: Camera;
  /** 真实比赛里下一脚传给了谁，几秒后。 */
  next?: { n: number; same: boolean; t: number } | null;
  match?: string;
  date?: string;
  clock?: string;
};

export type Spot = { n: number; gk: boolean; at: XY };

/** 某一瞬间的站位。 */
export type Moment = { carrier: number; ball: XY; blue: Spot[]; red: Spot[] };
