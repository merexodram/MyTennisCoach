"""Write pipeline results to the DuckDB database."""
from __future__ import annotations

import datetime as dt
import subprocess
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = Path(__file__).with_name("schema.sql")
DEFAULT_DB = ROOT / "data" / "tennis.duckdb"


def connect(path: str | Path = DEFAULT_DB) -> duckdb.DuckDBPyConnection:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path))
    con.execute(SCHEMA.read_text(encoding="utf-8"))
    return con


def _next_id(con, table: str, col: str) -> int:
    return con.execute(f"SELECT coalesce(max({col}), 0) + 1 FROM {table}").fetchone()[0]


def pipeline_version() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


# What a recreational or professional ball can physically do. Beyond these the
# tracking went wrong (two different balls joined, a ball thrown back between
# points) and the value is dropped rather than averaged in.
MAX_KMH = {"serve": 260.0}
MAX_KMH_OTHER = 200.0
MIN_KMH = 10.0
BOUNCE_LIMIT_M = (12.0, 22.0)          # |x|, |y| from the net centre: well outside the court's surroundings


def _sanitise(s) -> None:
    v = s.speed_kmh
    if v is not None and not (MIN_KMH <= v <= MAX_KMH.get(s.stroke, MAX_KMH_OTHER)):
        s.speed_kmh = None
    if s.bounce_xy_m is not None:
        bx, by = s.bounce_xy_m
        if abs(bx) > BOUNCE_LIMIT_M[0] or abs(by) > BOUNCE_LIMIT_M[1]:
            s.bounce_xy_m, s.in_court = None, None
            if str(s.outcome).startswith("error") or s.outcome == "fault":
                s.outcome = "in_play"


def _forced(rally_shots, fast_kmh) -> bool:
    """Was the last shot's error forced by the ball before it?

    Professional statisticians judge this by eye. Rule used here: forced when the
    incoming ball was among the fastest quarter of the session, or the hitter had
    to play from well outside the singles line or far behind the baseline.
    A return error after a serve that landed in is forced too.
    """
    from . import court
    last = rally_shots[-1]
    if len(rally_shots) < 2:
        return False
    prev = rally_shots[-2]
    if prev.stroke == "serve" and prev.in_court:
        return True
    if fast_kmh is not None and prev.speed_kmh and prev.speed_kmh >= fast_kmh:
        return True
    if last.contact_xy_m is not None:
        x, y = last.contact_xy_m
        if abs(x) > court.HALF_SINGLES + 1.2 or abs(y) > court.HALF_LENGTH + 3.5:
            return True
    return False


def save_session(con, info, shots, meta: dict) -> int:
    """Insert one processed video. Re-processing the same file replaces its rows."""
    old = con.execute("SELECT session_id FROM sessions WHERE video_file = ?", [str(info.path)]).fetchall()
    for (sid,) in old:
        con.execute("DELETE FROM pose_metrics WHERE shot_id IN (SELECT shot_id FROM shots WHERE session_id = ?)", [sid])
        for table in ("clips", "reviews", "session_metrics", "shots", "points", "sessions"):
            con.execute(f"DELETE FROM {table} WHERE session_id = ?", [sid])

    sid = _next_id(con, "sessions", "session_id")
    con.execute(
        "INSERT INTO sessions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [sid, meta.get("played_on") or dt.date.today(), meta.get("kind", "reference"),
         meta.get("source", "broadcast"), meta.get("player"), meta.get("opponent"),
         meta.get("surface"), meta.get("location"), meta.get("camera_view", "broadcast"),
         info.fps, info.width, info.height, info.duration_s, str(info.path),
         pipeline_version(), meta.get("notes")],
    )
    me_default = meta.get("me_side", "near")
    me_by_rally = meta.get("me_by_rally", {})
    technique = meta.get("technique", {})
    movement = meta.get("movement", {})
    fps = info.fps or 30.0
    speeds = sorted(s.speed_kmh for s in shots if s.speed_kmh)
    fast = speeds[int(0.75 * (len(speeds) - 1))] if len(speeds) >= 8 else None

    def who(side, rally=None):
        return "me" if side == me_by_rally.get(rally, me_default) else "opponent"

    point_ids: dict[int, int] = {}
    for rally in sorted({s.rally for s in shots}):
        rs = [s for s in shots if s.rally == rally]
        pid = _next_id(con, "points", "point_id")
        point_ids[rally] = pid
        last = rs[-1]
        winner, reason = None, None
        if last.outcome == "winner":
            winner, reason = who(last.hitter, rally), "winner"
        elif last.outcome == "fault" and len(rs) == 1:
            winner, reason = None, "fault"       # first or second serve: decided in metrics.py
        elif last.outcome.startswith("error") or last.outcome == "fault":
            winner = "opponent" if who(last.hitter, rally) == "me" else "me"
            reason = "forced_error" if _forced(rs, fast) else "unforced_error"
        last_frame = last.bounce_frame or last.frame
        mv = movement.get(rally, {})
        con.execute("INSERT INTO points (point_id, session_id, seq, start_frame, end_frame, server, rally_length, winner, "
                    "end_reason, me_distance_m, me_behind_baseline_m, seconds, me_side) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    [pid, sid, rally, rs[0].frame, last_frame, who(rs[0].hitter, rally), len(rs), winner, reason,
                     mv.get("distance_m"), mv.get("behind_baseline_m"), (last_frame - rs[0].frame) / fps,
                     me_by_rally.get(rally, me_default)])

    for s in shots:
        shid = _next_id(con, "shots", "shot_id")
        _sanitise(s)
        c, b = s.contact_xy_m or (None, None), s.bounce_xy_m or (None, None)
        fl = getattr(s, "flight", None)
        fv = (fl.net_clearance_m, fl.apex_m, None if fl.spin_rpm != fl.spin_rpm else fl.spin_rpm,
              fl.bounce_angle_deg, fl.hit_height_m, fl.fit_px) if fl is not None else (None,) * 6
        con.execute(
            "INSERT INTO shots (shot_id, session_id, point_id, seq, frame, t_s, hitter, stroke, contact_x_m, contact_y_m, "
            "bounce_x_m, bounce_y_m, in_court, speed_kmh, direction, depth, outcome, confidence, net_clearance_m, apex_m, "
            "spin_rpm, bounce_angle_deg, hit_height_m, flight_fit_px) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [shid, sid, point_ids[s.rally], s.seq, s.frame, s.frame / fps, who(s.hitter, s.rally), s.stroke,
             c[0], c[1], b[0], b[1], s.in_court, s.speed_kmh, s.direction, s.depth, s.outcome, s.confidence, *fv],
        )
        t = technique.get(s.frame)
        if t is not None and t.pose_frames >= 5:
            con.execute(
                """INSERT INTO pose_metrics (shot_id, contact_height_m, contact_front_m, knee_flex_deg,
                       hip_shoulder_sep_deg, elbow_angle_deg, trunk_tilt_deg, stance, split_step, swing_duration_s,
                       contact_reach_m, shoulder_turn_deg, off_hand_on_racket, pose_frames)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                [shid, t.contact_height_m, None, t.knee_flex_deg, t.hip_shoulder_sep_deg, t.elbow_angle_deg,
                 t.trunk_tilt_deg, t.stance, None, t.swing_duration_s, t.contact_reach_m, t.shoulder_turn_deg,
                 t.off_hand_on_racket, t.pose_frames],
            )
    return sid
