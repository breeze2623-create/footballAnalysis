import type { Camera, XY } from "./types";

/** 画面宽记为 1 时，16:9 画面高度的一半。 */
export const HALF_H = 9 / 32;

const mix = (v: number[], i: number) => {
  const k = Math.min(Math.max(i, 0), v.length - 1);
  const a = Math.floor(k);
  return a + 1 < v.length ? v[a] + (v[a + 1] - v[a]) * (k - a) : v[a];
};

/**
 * 返回一个投影函数：球场上的点 -> 画面上的 [横, 纵, 远近]。
 * 横从 0（左）到 1（右），纵从 0（上）到 0.5625（下）；落在镜头后面时返回 null。
 */
export function lens(cam: Camera, pitch: XY, i: number) {
  const pan = mix(cam.pan, i);
  const tilt = mix(cam.tilt, i);
  const zoom = mix(cam.zoom, i);
  const [sp, cp, st, ct] = [Math.sin(pan), Math.cos(pan), Math.sin(tilt), Math.cos(tilt)];
  return ([x, y]: XY): [number, number, number] | null => {
    // 先从“朝进攻方向”的坐标换回镜头所在的场地坐标
    const qx = cam.sign * (x - pitch[0] / 2) - cam.pos[0];
    const qy = cam.sign * (pitch[1] / 2 - y) - cam.pos[1];
    const depth = qx * sp * ct + qy * cp * ct + cam.pos[2] * st;
    if (depth < 1) return null;
    const right = qx * cp - qy * sp;
    const up = qx * sp * st + qy * cp * st - cam.pos[2] * ct;
    return [0.5 + (zoom * right) / depth, HALF_H - (zoom * up) / depth, depth];
  };
}

export const inShot = (p: [number, number, number] | null, margin = 0) =>
  !!p && p[0] >= margin && p[0] <= 1 - margin && p[1] >= margin && p[1] <= 2 * HALF_H - margin;
