"""A session from a camera that cannot track the ball (on the ground, far end
too small): rallies from the sound, "me" from the colour of my shorts.

    python scripts/sound_session.py part1.mp4 [part2.mp4 ...] [--kind match] [--date 2026-12-03]

1. the sound of every part is extracted and the rallies found (sound.py);
2. two frames of every rally are checked with the pose model: am I the near
   player (shorts colour from data/player.json "shorts", e.g. "green")?
3. the session goes into the database: one point per rally with its
   duration, an estimate of the shots, and my end;
4. the metrics are computed and a statistics report written to
   outputs/coach/session_NNNN/stats.md;
5. a summary video of the rallies where I am at the near end:
   outputs/summary_<date>.mp4 (leave out with --no-summary).

Ball speed, bounces, in/out, errors and winners need ball tracking and are
not available this way.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from mytenniscoach import db, metrics, render, sound, video  # noqa: E402

# OpenCV hue (0-180) of common shorts colours; black and white go by brightness.
HUES = {"green": (25, 90), "blue": (95, 128), "red": (0, 10), "yellow": (18, 35), "orange": (8, 22),
        "purple": (128, 160), "pink": (150, 175)}


def player() -> dict:
    p = ROOT / "data" / "player.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def is_colour(hsv, name: str) -> bool:
    h, s, v = hsv
    if name == "black":
        return v < 60
    if name == "white":
        return s < 40 and v > 170
    lo, hi = HUES[name]
    return lo <= h <= hi and s > 25 and v > 30


def frame_at(ffmpeg: str, path: Path, t: float):
    import cv2
    out = subprocess.run([ffmpeg, "-v", "error", "-ss", f"{t:.2f}", "-i", str(path), "-frames:v", "1",
                          "-vf", "scale=1920:-2", "-f", "image2pipe", "-vcodec", "mjpeg", "-"],
                         capture_output=True, timeout=120)
    if not out.stdout:
        return None
    return cv2.imdecode(np.frombuffer(out.stdout, np.uint8), cv2.IMREAD_COLOR)


def shorts_of_people(model, frame) -> list:
    """(box height, shorts HSV) of every person, from the hip-to-knee line."""
    import cv2
    r = model.predict(frame, imgsz=1280, verbose=False, conf=0.25)[0]
    if r.boxes is None or len(r.boxes) == 0:
        return []
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    out = []
    for b, k, c in zip(r.boxes.xyxy.cpu().numpy(), r.keypoints.xy.cpu().numpy(), r.keypoints.conf.cpu().numpy()):
        px = []
        for hip, knee in ((11, 13), (12, 14)):
            if c[hip] > 0.3 and c[knee] > 0.3:
                for t in np.linspace(0.15, 0.55, 9):
                    q = k[hip] + (k[knee] - k[hip]) * t
                    x, y = int(q[0]), int(q[1])
                    if 0 <= y < frame.shape[0] and 0 <= x < frame.shape[1]:
                        px.append(hsv[y, x])
        if len(px) >= 4:
            out.append((float(b[3] - b[1]), np.median(np.array(px), axis=0)))
    return out


def find_rallies(parts: list[Path], ffmpeg: str, shorts: str, min_px: float) -> list[dict]:
    from ultralytics import YOLO
    from mytenniscoach import upstream
    model = YOLO(str(upstream.MODELS / "yolov8s-pose.pt"))
    audio_dir = ROOT / "outputs" / "cache" / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    rallies = []
    for i, part in enumerate(parts):
        wav = audio_dir / f"{part.stem}.wav"
        if not wav.exists():
            subprocess.check_call([ffmpeg, "-v", "error", "-y", "-i", str(part), "-vn", "-ac", "1", "-ar", "22050",
                                   "-c:a", "pcm_s16le", str(wav)])
        t, s = sound.events(wav)
        rs = sound.rallies(t, s)
        for r in rs:
            r["part"] = i
            seen = []
            for frac in (0.35, 0.7):
                fr = frame_at(ffmpeg, part, r["start"] + (r["end"] - r["start"]) * frac)
                if fr is not None:
                    seen += [is_colour(c, shorts) for h, c in shorts_of_people(model, fr) if h >= min_px]
            r["me_near"] = any(seen)
        print(f"{part.name}: {len(rs)} rallies, me at the near end in {sum(r['me_near'] for r in rs)}")
        rallies += rs
    return rallies


def store(con, parts: list[Path], infos: list, rallies: list[dict], kind: str, played_on: str) -> int:
    first = parts[0]
    for (sid,) in con.execute("SELECT session_id FROM sessions WHERE video_file = ?", [str(first)]).fetchall():
        con.execute("DELETE FROM pose_metrics WHERE shot_id IN (SELECT shot_id FROM shots WHERE session_id = ?)", [sid])
        for t in ("clips", "reviews", "session_metrics", "shots", "points", "sessions"):
            con.execute(f"DELETE FROM {t} WHERE session_id = ?", [sid])
    sid = (con.execute("SELECT coalesce(max(session_id), 0) + 1 FROM sessions").fetchone()[0])
    fps = infos[0].fps
    offsets = np.cumsum([0.0] + [inf.duration_s for inf in infos[:-1]])
    total = float(sum(inf.duration_s for inf in infos))
    notes = {"method": "sound", "parts": [p.name for p in parts],
             "quality": {"rallies_heard": len(rallies), "me_near": sum(r["me_near"] for r in rallies)}}
    con.execute("INSERT INTO sessions (session_id, played_on, kind, source, video_file, duration_s, fps, width, height, "
                "camera_view, notes) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                [sid, played_on, kind, "action_cam", str(first), total, fps, infos[0].width, infos[0].height,
                 "ground", json.dumps(notes)])
    for n, r in enumerate(sorted(rallies, key=lambda r: (r["part"], r["start"])), start=1):
        pid = con.execute("SELECT coalesce(max(point_id), 0) + 1 FROM points").fetchone()[0]
        a = offsets[r["part"]] + r["start"]
        b = offsets[r["part"]] + r["end"]
        con.execute("INSERT INTO points (point_id, session_id, seq, start_frame, end_frame, rally_length, seconds, me_side) "
                    "VALUES (?,?,?,?,?,?,?,?)",
                    [pid, sid, n, int(a * fps), int(b * fps), r["shots_est"], b - a, "near" if r["me_near"] else None])
    return sid


def report(con, sid: int, rallies: list[dict], parts: list[Path], infos: list) -> Path:
    vals = metrics.compute(con, sid)
    played_on, kind = con.execute("SELECT played_on, kind FROM sessions WHERE session_id = ?", [sid]).fetchone()
    secs = np.array([r["end"] - r["start"] for r in rallies])
    shots = np.array([r["shots_est"] for r in rallies])
    near = [r for r in rallies if r["me_near"]]
    total = sum(i.duration_s for i in infos) / 60
    lines = [f"# Statistics: session {sid} ({played_on}, {kind})", "",
             "Camera on the ground behind the court: the ball could not be tracked, so rallies were found from the "
             "sound of the ball and your end from the colour of your shorts. Shots are estimated as half the "
             "ball sounds (a hit and a bounce each).", "",
             "| | |", "|---|---|",
             f"| Recording | {total:.0f} min in {len(parts)} parts |",
             f"| Rallies heard | {len(rallies)} |",
             f"| Ball in play | {secs.sum() / 60:.1f} min ({vals.get('time_in_play_pct', (0,))[0]:.0f} % of the recording) |",
             f"| Rallies per 10 minutes | {10 * len(rallies) / total:.1f} |",
             f"| Average rally | {secs.mean():.1f} s, about {shots.mean():.1f} shots |",
             f"| Longest rally | {secs.max():.1f} s, about {shots.max()} shots |",
             f"| Rallies of about 1-4 / 5-8 / 9+ shots | {(shots <= 4).sum()} / {((shots >= 5) & (shots <= 8)).sum()} / {(shots >= 9).sum()} |",
             f"| Rallies with you at the near end | {len(near)} ({sum(r['end'] - r['start'] for r in near) / 60:.1f} min) |",
             "", "## Per part", "", "| Part | Length | Rallies | In play | You near | Avg rally |", "|---|---|---|---|---|---|"]
    for i, (p, inf) in enumerate(zip(parts, infos)):
        rs = [r for r in rallies if r["part"] == i]
        if not rs:
            continue
        s = np.array([r["end"] - r["start"] for r in rs])
        lines.append(f"| {p.stem} | {inf.duration_s / 60:.0f} min | {len(rs)} | {s.sum() / 60:.1f} min | "
                     f"{sum(r['me_near'] for r in rs)} | {s.mean():.1f} s |")
    lines += ["", "## Longest rallies", "", "| Part | Time | Duration | Shots (est.) | You near |", "|---|---|---|---|---|"]
    for r in sorted(rallies, key=lambda r: r["end"] - r["start"], reverse=True)[:8]:
        m, s = divmod(int(r["start"]), 60)
        lines.append(f"| {parts[r['part']].stem[-3:]} | {m:02d}:{s:02d} | {r['end'] - r['start']:.1f} s | "
                     f"{r['shots_est']} | {'yes' if r['me_near'] else 'no'} |")
    lines += ["", "Not available from this camera position: serve, in/out, errors, winners, ball speed, "
              "net clearance, court position. Raise the camera 2-3 m behind the baseline for those.", ""]
    out = ROOT / "outputs" / "coach" / f"session_{sid:04d}" / "stats.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+")
    ap.add_argument("--db", default=str(db.DEFAULT_DB))
    ap.add_argument("--kind", default=None, choices=["match", "training"])
    ap.add_argument("--date", default=None)
    ap.add_argument("--min-px", type=float, default=80.0, help="near player at least this tall (1080p pixels)")
    ap.add_argument("--rallies-json", default=None, help="use rallies found earlier (skips sound and pictures)")
    ap.add_argument("--no-summary", action="store_true")
    args = ap.parse_args()
    ffmpeg = render.find_ffmpeg()
    if ffmpeg is None:
        raise SystemExit("ffmpeg is needed.")
    parts = [Path(p).resolve() for p in sorted(args.parts)]
    infos = [video.probe(p) for p in parts]
    pl = player()
    shorts = pl.get("shorts", "green")
    if args.rallies_json:
        rallies = json.loads(Path(args.rallies_json).read_text())
    else:
        rallies = find_rallies(parts, ffmpeg, shorts, args.min_px)
        cache = ROOT / "outputs" / "cache" / f"{parts[0].stem}_rallies.json"
        cache.write_text(json.dumps(rallies))
    from mytenniscoach.process import recording_date
    played_on = args.date or recording_date(parts[0]) or dt.date.today().isoformat()
    kind = args.kind or pl.get("default_kind", "training")
    con = db.connect(args.db)
    sid = store(con, parts, infos, rallies, kind, played_on)
    metrics.store(con, sid)
    rep = report(con, sid, rallies, parts, infos)
    con.close()
    print(f"Session {sid} saved; statistics: {rep}")
    if not args.no_summary:
        subprocess.call([sys.executable, str(ROOT / "scripts" / "summary.py"), "--db", args.db, "--session", str(sid),
                         "--side", "near", "--min-shots", "1"])


if __name__ == "__main__":
    main()
