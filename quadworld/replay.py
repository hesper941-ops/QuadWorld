"""Render real saved MuJoCo poses to MP4 and record the frame-to-data mapping."""

import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path

import imageio_ffmpeg
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .sim import SCENE


def replay(root, names):
    rows = [json.loads(line) for line in (root / "run.jsonl").read_text(encoding="utf-8").splitlines()]
    episodes = {row["trajectory_id"]: row for row in rows}
    m = mj.MjModel.from_xml_path(str(SCENE))
    d = mj.MjData(m)
    fps, width, height = 25, 640, 400
    camera = mj.MjvCamera()
    camera.distance, camera.azimuth, camera.elevation = 1.45, 128, -18
    font = ImageFont.load_default(size=18)
    small = ImageFont.load_default(size=15)
    out = root / "video"
    out.mkdir(exist_ok=True)
    with mj.Renderer(m, width=width, height=height) as renderer:
        for name in names:
            row = episodes[name]
            path = out / f"{name}.mp4"
            with np.load(root / row["file"], allow_pickle=False) as source:
                arrays = {key: source[key] for key in ("time_s", "qpos", "qvel", "roll_pitch_deg", "height_m",
                                                        "sim_start_s", "sim_disturbance_active")}
            times = arrays["time_s"]
            timeline = np.arange(0, times[-1] + 1e-8, 1 / fps)
            indices = np.minimum(np.searchsorted(times, timeline - 1e-8), len(times) - 1).tolist()
            indices += [len(times) - 1] * 12
            frames = imageio_ffmpeg.write_frames(str(path), (width, height), fps=fps, codec="libx264",
                                                quality=7, macro_block_size=1,
                                                output_params=["-movflags", "+faststart"])
            frames.send(None)
            try:
                with (out / f"{name}.frames.csv").open("w", newline="", encoding="utf-8") as handle:
                    mapping = csv.writer(handle)
                    mapping.writerow(["video_frame", "video_s", "state_index", "simulation_s"])
                    for number, i in enumerate(indices):
                        t = times[i]
                        d.qpos[:] = arrays["qpos"][i]
                        d.qvel[:] = arrays["qvel"][i]
                        d.time = t
                        mj.mj_forward(m, d)
                        camera.lookat[:] = [d.qpos[0], d.qpos[1], 0.18]
                        renderer.update_scene(d, camera=camera)
                        frame = Image.fromarray(renderer.render())
                        pen = ImageDraw.Draw(frame)
                        pen.rectangle((0, 0, width, 66), fill="#141a21")
                        pen.rectangle((0, height - 33, width, height), fill="#141a21")
                        phrase = row["outcome"].replace("_", " ").upper()
                        if "source_group" in row and row["kind"] != row["outcome"]:
                            phrase = f"{row['kind'].replace('_', ' ').upper()} / {phrase}"
                        pen.text((16, 10), f"Unitree A1  /  {name}  /  {phrase}", font=font, fill="white")
                        command = ", ".join(f"{x:.2f}" for x in row["command"])
                        pen.text((16, 38), f"t {t:.3f} s   |   Command vx, vy, yaw: {command}", font=small,
                                 fill="#d8e0e9")
                        onset = row["event_onset_s"]
                        confirmed = row["event_confirmed_s"]
                        step = np.searchsorted(arrays["sim_start_s"], t + 1e-9, side="right") - 1
                        active = t < times[-1] - 1e-9 and arrays["sim_disturbance_active"][step]
                        status, color = ("Disturbance active", "#ffcf82") if active else ("", "#d8e0e9")
                        if onset is not None and t >= onset - 1e-9:
                            status, color = f"Onset {onset:.3f} s", "#ff9b93"
                            if t >= confirmed - 1e-9:
                                status += f" / Confirmed {confirmed:.3f} s"
                        tilt = np.max(np.abs(arrays["roll_pitch_deg"][i]))
                        z = arrays["height_m"][i]
                        pen.text((16, height - 25), f"Height {z:.3f} m   |   Tilt {tilt:.1f} deg", font=small,
                                 fill="#d8e0e9")
                        pen.text((width - 16, height - 25), status, anchor="rt", font=small, fill=color)
                        frames.send(np.asarray(frame).copy())
                        mapping.writerow([number, f"{number / fps:.6f}", i, f"{t:.6f}"])
            finally:
                frames.close()
            if not path.is_file() or path.stat().st_size < 1024:
                raise RuntimeError(f"FFmpeg failed to write {path}")
            print(f"{name}: {len(indices)} frames at {fps} fps, {path.stat().st_size} bytes", flush=True)


def verify_replays(root, names):
    rows = [json.loads(line) for line in (root / "run.jsonl").read_text(encoding="utf-8").splitlines()]
    episodes = {row["trajectory_id"]: row for row in rows}
    records = []
    for name in names:
        movie = root / "video" / f"{name}.mp4"
        count, duration = imageio_ffmpeg.count_frames_and_secs(str(movie))
        with movie.with_suffix(".frames.csv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        with np.load(root / episodes[name]["file"], allow_pickle=False) as file:
            times = file["time_s"]
        assert count == len(rows) and count > 0
        for i, row in enumerate(rows):
            assert int(row["video_frame"]) == i and abs(float(row["video_s"]) - i/25) < 1e-6
            assert abs(float(row["simulation_s"]) - times[int(row["state_index"])]) < 1e-6
        assert int(rows[-1]["state_index"]) == len(times)-1
        with movie.open("rb") as handle:
            digest = file_digest(handle, "sha256").hexdigest()
        records.append(dict(file=movie.name, decoded_frames=count, playback_s=duration, sha256=digest))
    (root / "video_checks.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run_dir", type=Path)
    cli.add_argument("trajectory_id", nargs="*")
    cli.add_argument("--selection", type=Path)
    args = cli.parse_args()
    if bool(args.trajectory_id) == bool(args.selection):
        cli.error("Supply either trajectory IDs or a JSON selection file")
    selection = args.trajectory_id or json.loads(args.selection.read_text(encoding="utf-8"))
    replay(args.run_dir, selection)
    verify_replays(args.run_dir, selection)
