import type { Side } from "@/lib/types";

export const COLOR = { blue: "#1d56b3", red: "#c8402a", ink: "#1c2420", sun: "#f2b705", line: "#a9b8ab", grass: "#eef3ea" };

type Props = {
  side: Side;
  n: number;
  x: number;
  y: number;
  r: number;
  /** solid：空着；dashed：没人管但球传不到。 */
  ring?: "solid" | "dashed" | null;
  picked?: boolean;
  lifted?: boolean;
  faded?: boolean;
  onEnter?: () => void;
};

/** 蓝队圆形，红队方形：不靠颜色也分得清。 */
export function Marker({ side, n, x, y, r, ring, picked, lifted, faded, onEnter }: Props) {
  const q = r * 0.92;
  const label = `${side === "blue" ? "蓝队" : "红队"} ${n} 号${ring === "solid" ? "，空着" : ""}`;
  return (
    <g
      transform={`translate(${x} ${y})`}
      opacity={faded ? 0.45 : 1}
      role={onEnter ? "button" : "img"}
      aria-label={label}
      aria-pressed={onEnter ? !!picked : undefined}
      tabIndex={onEnter ? 0 : undefined}
      onKeyDown={onEnter && ((e) => (e.key === "Enter" || e.key === " ") && (e.preventDefault(), onEnter()))}
      className="marker"
    >
      {lifted && <circle r={r * 2.6} fill={COLOR.red} fillOpacity={0.16} />}
      {ring === "solid" && <circle r={r * 1.75} fill={COLOR.sun} fillOpacity={0.36} stroke={COLOR.sun} strokeWidth={r * 0.24} />}
      {ring === "dashed" && <circle r={r * 1.7} fill="none" stroke={COLOR.sun} strokeWidth={r * 0.2} strokeDasharray={`${r * 0.55} ${r * 0.45}`} />}
      {picked && <circle r={r * 1.62} fill="none" stroke={COLOR.ink} strokeWidth={r * 0.26} />}
      {side === "blue" ? (
        <circle r={r} fill={COLOR.blue} stroke="#fff" strokeWidth={r * 0.14} />
      ) : (
        <rect x={-q} y={-q} width={q * 2} height={q * 2} rx={r * 0.28} fill={COLOR.red} stroke="#fff" strokeWidth={r * 0.14} />
      )}
      <text y={r * 0.38} fontSize={r * 1.08} fontWeight={700} textAnchor="middle" fill="#fff">
        {n}
      </text>
    </g>
  );
}

export function Ball({ x, y, r }: { x: number; y: number; r: number }) {
  return <circle cx={x} cy={y} r={r} fill="#fff" stroke={COLOR.ink} strokeWidth={r * 0.45} />;
}

export function Arrow({ from, to, w, color, dashed, short = 0 }: { from: [number, number]; to: [number, number]; w: number; color: string; dashed?: boolean; short?: number }) {
  const [dx, dy] = [to[0] - from[0], to[1] - from[1]];
  const d = Math.hypot(dx, dy);
  if (d < short + w * 4) return null;
  const [ux, uy] = [dx / d, dy / d];
  const tip = [to[0] - ux * short, to[1] - uy * short];
  const h = w * 3.4;
  const neck = [tip[0] - ux * h, tip[1] - uy * h];
  return (
    <g pointerEvents="none">
      <line x1={from[0]} y1={from[1]} x2={neck[0]} y2={neck[1]} stroke={color} strokeWidth={w} strokeDasharray={dashed ? `${w * 2.6} ${w * 1.8}` : undefined} />
      <path d={`M${tip[0]} ${tip[1]} L${neck[0] - uy * h * 0.55} ${neck[1] + ux * h * 0.55} L${neck[0] + uy * h * 0.55} ${neck[1] - ux * h * 0.55} Z`} fill={color} />
    </g>
  );
}
