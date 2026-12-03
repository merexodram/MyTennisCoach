"""Summary video: only the rallies, without the walking, ball fetching and
change-overs, in one file across one or several sessions.

    python scripts/summary.py                      # latest session
    python scripts/summary.py --session 11 12 13   # several sessions, in order played
    python scripts/summary.py --side near          # only rallies where I play at the near end

--side auto (default) keeps far-end rallies only if I am big enough in the
picture to be seen there (player height in the working copy at least
--min-far-px pixels); otherwise only the near-end rallies go in.

Each rally gets a small caption: session date, rally number, number of
shots, my end and, when known, who won the point. The video comes from the
1080p working copy (outputs/cache/<name>_work.mp4), or from the recording
itself when the working copy is gone.
Output: outputs/summary_<dates>.mp4
"""
from __future__ import annotations

import argparse
import json
import pickle
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mytenniscoach import db, render, video  # noqa: E402

FONTS = ["/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf",
         "/Library/Fonts/Arial.ttf", "C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/arial.ttf",
         "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]


def font() -> str | None:
    for f in FONTS:
        if Path(f).exists():
            return f
    try:
        out = subprocess.run(["fc-match", "-f", "%{file}", "sans:bold"], capture_output=True, text=True, timeout=10)
        if out.stdout and Path(out.stdout).exists():
            return out.stdout
    except Exception:
        pass
    return None


def source_video(video_file: str) -> Path | None:
    p = Path(video_file)
    stem = p.stem[:-5] if p.stem.endswith("_work") else p.stem
    for cand in (ROOT / "outputs" / "cache" / f"{stem}_work.mp4", p, ROOT / "data" / "raw" / p.name):
        if cand.exists():
            return cand
    return None


def my_side(con, point_id: int, stored: str | None) -> str | None:
    """My end in a rally: stored by the analysis, else from where my strokes were hit."""
    if stored in ("near", "far"):
        return stored
    rows = con.execute("SELECT hitter, contact_y_m FROM shots WHERE point_id = ? AND contact_y_m IS NOT NULL",
                       [point_id]).fetchall()
    votes = [np.sign(y) if h == "me" else -np.sign(y) for h, y in rows]
    if not votes or sum(votes) == 0:
        return None
    return "near" if sum(votes) > 0 else "far"


def far_size_px(video_file: str, rallies: list, fps: float) -> float | None:
    """Median height (working-copy pixels) of me at the far end, from the saved tracks."""
    stem = Path(video_file).stem
    stem = stem[:-5] if stem.endswith("_work") else stem
    cache = ROOT / "outputs" / "cache" / f"{stem}_tracks.pkl"
    if not cache.exists():
        return None
    from mytenniscoach import players
    tr = pickle.loads(cache.read_bytes())
    chosen = players.select(tr["boxes"], tr["Hs"])
    hs = []
    for a, b, side in rallies:
        if side != "far":
            continue
        for f in range(a, min(b, len(chosen)), max(1, int(fps))):
            p = chosen[f].get("far")
            if p is not None:
                hs.append(p[0][3] - p[0][1])
    return float(np.median(hs)) if hs else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(db.DEFAULT_DB))
    ap.add_argument("--session", type=int, nargs="*", help="session numbers (default: the latest)")
    ap.add_argument("--side", choices=["auto", "near", "far", "both"], default="auto")
    ap.add_argument("--min-far-px", type=float, default=90.0,
                    help="auto: far-end rallies only if I am at least this tall there (pixels in the 1080p copy)")
    ap.add_argument("--min-shots", type=int, default=2, help="leave out rallies shorter than this (missed serves)")
    ap.add_argument("--before", type=float, default=2.5, help="seconds before the first stroke (serve preparation)")
    ap.add_argument("--after", type=float, default=2.0, help="seconds after the last bounce")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ffmpeg = render.find_ffmpeg()
    if ffmpeg is None:
        raise SystemExit("ffmpeg is needed.")
    con = db.connect(args.db)
    sids = args.session or [con.execute("SELECT max(session_id) FROM sessions WHERE kind <> 'reference'").fetchone()[0]]
    sessions = con.execute(f"SELECT session_id, played_on, video_file, notes FROM sessions WHERE session_id IN "
                           f"({','.join('?' * len(sids))}) ORDER BY played_on, session_id", sids).fetchall()
    if not sessions:
        raise SystemExit("No such session.")
    fnt = font()
    work = Path(tempfile.mkdtemp(prefix="summary_"))
    parts, total, kept_n, all_n = [], 0.0, 0, 0
    try:
        for sid, played_on, vfile, notes in sessions:
            try:
                meta = json.loads(notes or "{}")
            except Exception:
                meta = {}
            # A session made from several camera files (sound_session.py): cut from the parts.
            part_files = [Path(vfile).with_name(n) for n in meta.get("parts", [])]
            part_files = [p if p.exists() else ROOT / "data" / "raw" / p.name for p in part_files]
            if part_files and all(p.exists() for p in part_files):
                src = part_files[0]
            else:
                part_files = []
                src = source_video(vfile)
            if src is None:
                print(f"Session {sid}: video not found ({Path(vfile).name}); skipped")
                continue
            info = video.probe(src)
            offsets = []
            if part_files:
                acc = 0.0
                for p in part_files:
                    offsets.append((acc, p))
                    acc += video.probe(p).duration_s
            fps = info.fps
            # Analysis frames are working-copy frames; scale if cutting from the recording itself.
            scale = 1.0
            if not src.stem.endswith("_work"):
                work_fps = fps
                while work_fps > 32:
                    work_fps /= 2.0
                scale = fps / work_fps
            pts = con.execute("SELECT point_id, seq, start_frame, end_frame, rally_length, winner, me_side "
                              "FROM points WHERE session_id = ? ORDER BY start_frame", [sid]).fetchall()
            rallies = []
            for pid, seq, a, b, n, winner, side in pts:
                all_n += 1
                if a is None or (n or 0) < args.min_shots:
                    continue
                rallies.append((int(a), int(b or a), my_side(con, pid, side), seq, n, winner))
            wfps = fps / scale
            mode = args.side
            if mode == "auto" and meta.get("method") == "sound":
                mode = "near"                                # far end not seen by a ground-level camera
            if mode == "auto":
                h = far_size_px(vfile, [(a, b, s) for a, b, s, *_ in rallies], wfps)
                mode = "both" if h is not None and h >= args.min_far_px else "near"
                print(f"Session {sid}: me at the far end about {h:.0f} px tall" if h else
                      f"Session {sid}: far-end size unknown", f"-> {'all rallies' if mode == 'both' else 'near end only'}")
            keep = [r for r in rallies if mode == "both" or r[2] == mode]
            # Merge rallies that follow each other closely into one cut.
            cuts = []
            for a, b, side, seq, n, winner in keep:
                s, e = a / wfps - args.before, b / wfps + args.after
                s = max(0.0, s)
                shots = f"about {n} shots" if meta.get("method") == "sound" else f"{n} shots"
                label = f"{played_on}  rally {seq}  {shots}  {'near' if side == 'near' else 'far'} end"
                if winner in ("me", "opponent"):
                    label += "  point: " + ("you" if winner == "me" else "opponent")
                if cuts and s - cuts[-1][1] < 1.0:
                    cuts[-1] = (cuts[-1][0], e, cuts[-1][2])
                else:
                    cuts.append((s, e, label))
            kept_n += len(keep)
            for i, (s, e, label) in enumerate(cuts):
                out = work / f"{sid:04d}_{i:04d}.ts"
                cut_src = src
                if offsets:                                  # which part holds this moment
                    off, cut_src = [o for o in offsets if o[0] <= s][-1]
                    s, e = s - off, e - off
                vf = "scale=-2:1080"
                if fnt:
                    safe = label.replace(":", "\\:").replace("'", "")
                    vf += (f",drawtext=fontfile='{fnt}':text='{safe}':x=24:y=24:fontsize=30:fontcolor=white:"
                           "box=1:boxcolor=black@0.55:boxborderw=10")
                cmd = [ffmpeg, "-y", "-v", "error", "-ss", f"{s:.2f}", "-i", str(cut_src), "-t", f"{e - s:.2f}",
                       "-vf", vf, "-r", f"{wfps:.3f}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
                       "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-ar", "48000", "-ac", "2", str(out)]
                if subprocess.call(cmd) == 0 and out.exists():
                    parts.append(out)
                    total += e - s
            print(f"Session {sid} ({played_on}): {len(keep)} of {len(rallies)} rallies kept, {len(cuts)} cuts")
        if not parts:
            raise SystemExit("Nothing to put in the summary.")
        dates = sorted({str(p) for _, p, _ in sessions})
        out = Path(args.out) if args.out else ROOT / "outputs" / f"summary_{dates[0]}{'_' + dates[-1] if len(dates) > 1 else ''}.mp4"
        lst = work / "list.txt"
        lst.write_text("".join(f"file '{p.as_posix()}'\n" for p in parts), encoding="utf-8")
        subprocess.check_call([ffmpeg, "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                               "-c", "copy", "-movflags", "+faststart", str(out)])
        print(f"Summary: {out}  ({total / 60:.1f} min, {kept_n} of {all_n} rallies)")
    finally:
        shutil.rmtree(work, ignore_errors=True)
        con.close()


if __name__ == "__main__":
    main()
