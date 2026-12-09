import math
import re


def clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(math.sqrt(a))


def gs_weight(goal_diff: int) -> float:
    ad = abs(int(goal_diff))
    return 1.0 if ad <= 1 else (0.7 if ad == 2 else 0.3)


def normalize_name(name: str) -> str:
    return re.sub(r"[^a-z]", "", str(name or "").lower())


CHANNEL_KEYS = (
    "Left_Wing",
    "Left_HalfSpace",
    "Center",
    "Right_HalfSpace",
    "Right_Wing",
)

CHANNEL_ZH_MAP = {
    "Left_Wing": "左边路",
    "Left_HalfSpace": "左肋部",
    "Center": "中路",
    "Right_HalfSpace": "右肋部",
    "Right_Wing": "右边路",
}


def slice_channel(y: float, pitch_w: float) -> str:
    """Five-channel pitch slicing consistent with V2.1 Engine 1 geometry."""
    ratio = min(max(float(y) / max(float(pitch_w), 1.0), 0.0), 1.0)
    if ratio < 0.2:
        return "Left_Wing"
    if ratio < 0.4:
        return "Left_HalfSpace"
    if ratio < 0.6:
        return "Center"
    if ratio < 0.8:
        return "Right_HalfSpace"
    return "Right_Wing"


def compute_five_channels_from_shots(df_shots, team_id: int, only_11v11: bool = True) -> dict:
    """Compute 5-channel NPxG for/against and shot counts from a shot events DataFrame."""
    channels = {
        k: {"npxg_for": 0.0, "npxg_against": 0.0, "shots_for": 0, "shots_against": 0, "net_npxg": 0.0}
        for k in CHANNEL_KEYS
    }
    if df_shots is None or len(df_shots) == 0:
        return channels

    s = df_shots[~df_shots["is_penalty"]].copy()
    if only_11v11 and "is_11v11" in s.columns:
        s = s[s["is_11v11"]].copy()
    if len(s) == 0:
        return channels

    pitch_w = 100.0 if float(s["y"].max()) > 75.0 else 68.0
    tid = int(team_id)
    for _, sh in s.iterrows():
        ch = slice_channel(float(sh["y"]), pitch_w)
        xg_v = float(sh["xg"])
        if int(sh["team_id"]) == tid:
            channels[ch]["npxg_for"] += xg_v
            channels[ch]["shots_for"] += 1
        else:
            channels[ch]["npxg_against"] += xg_v
            channels[ch]["shots_against"] += 1

    for k in CHANNEL_KEYS:
        channels[k]["npxg_for"] = round(channels[k]["npxg_for"], 3)
        channels[k]["npxg_against"] = round(channels[k]["npxg_against"], 3)
        channels[k]["net_npxg"] = round(channels[k]["npxg_for"] - channels[k]["npxg_against"], 3)
    return channels

