"""Builds FurGood Studio V2 HD Demo Video (docs/furgood_demo_video_v2.mp4):
- Natural neural voiceover via edge-tts (en-US-AndrewNeural)
- Millisecond-synced burned-in .ass subtitles from edge-tts SentenceBoundary events
- Real interactive motion captures from live HTTPS https://luoj946.github.io/furgood-studio/
  via Chrome CDP 9225 (EN/BM/中文 switch, Engine 1 scorer + FPX checkout, Engine 2 v2 ONNX
  distilled inference + 64-dim Shelter Twin match + 3 PawCard themes, Engine 3 NAT vs Bot Shield,
  Unit Economics & 2-line embed)
- Hardware-accelerated H.264 (h264_nvenc) + AAC assembly (<= 3:00)
"""

import asyncio
import base64
import json
import subprocess
import time
import urllib.request
from pathlib import Path

import edge_tts
import websocket

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "docs" / "video_assets_v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_MP4 = ROOT / "docs" / "furgood_demo_video_v2.mp4"
LIVE_URL = "https://luoj946.github.io/furgood-studio/"
FFMPEG = r"C:\Users\luojie\Desktop\app\ffmpeg-n8.1-7-ga3475e2554-win64-lgpl-8.1\bin\ffmpeg.EXE"
FFPROBE = r"C:\Users\luojie\Desktop\app\ffmpeg-n8.1-7-ga3475e2554-win64-lgpl-8.1\bin\ffprobe.EXE"
VOICE = "en-US-AndrewNeural"


def load_v2_metrics():
    m2 = json.loads((ROOT / "models" / "engine2_v2_metrics.json").read_text(encoding="utf-8"))
    t_rmse = m2["teachers"]["dual_teacher_blend"]["rmse"]
    s_rmse = m2["v2_distilled_student_oof"]["rmse"]
    s_auc = m2["v2_student_12attr_mean_roc_auc"]
    onnx_mb = m2["onnx_v2_fp32"]["size_mb"]
    return t_rmse, s_rmse, s_auc, onnx_mb


def build_scenes():
    t_rmse, s_rmse, s_auc, onnx_mb = load_v2_metrics()
    return [
        {
            "id": "01_problem_trilingual",
            "text": (
                "On PetFinder.my, nearly 28 percent of rescued pets wait over 100 days without adoption, "
                "and pets listed by individual rescuers are 2.38 times more likely to get left behind than those at large shelters. "
                "Meet FurGood Studio and RescueFund: a zero-server-GPU fundraising system built for Malaysia, "
                "supporting English, Bahasa Melayu, and Chinese, and running all three AI engines directly inside the browser "
                "for just 15 cents per thousand monthly active users."
            ),
        },
        {
            "id": "02_engine1_checkout",
            "text": (
                "Engine 1 uses strict Rescuer-Grouped 5-fold cross-validation across all 14,993 profiles, "
                "reaching 0.744 calibrated ROC-AUC, 0.0037 calibration error, and 2.03 times top-20-percent lift. "
                "Rescuers can score any custom listing live, translate long-stay risk and medical gaps into transparent Ringgit goals, "
                "and accept simulated Malaysian FPX and DuitNow QR micro-donations with zero friction."
            ),
        },
        {
            "id": "03_engine2_distill_twin",
            "text": (
                f"Engine 2 upgrades browser vision via Dual-Teacher Knowledge Distillation. "
                f"An offline Swin-Base and ConvNeXt-Base teacher stack achieves {t_rmse:.2f} Pawpularity RMSE, "
                f"distilled into a compact {onnx_mb:.1f}-megabyte dual-head MobileNetV3 ONNX student running 100 percent in browser WebAssembly. "
                f"It improves 5-fold browser RMSE to {s_rmse:.2f} with {s_auc:.3f} 12-attribute AUC, "
                f"while outputting a 64-dimensional vector that instantly matches any uploaded pet to its closest long-stay Shelter Twin to sponsor."
            ),
        },
        {
            "id": "04_pawcard_themes",
            "text": (
                "Every photo scored on-device generates a viral, downloadable HTML5 Canvas PawCard "
                "with three Malaysian shelter themes: Teal Rescue, Urgent Care Gold, and Malaysia Festive. "
                "No uploaded photo ever leaves the user's device, turning organic pet-lover shares into micro-donations and sponsor matches."
            ),
        },
        {
            "id": "05_engine3_shield",
            "text": (
                "To protect sponsor-matched pools from click farms without blocking legitimate Malaysian office or university Wi-Fi users, "
                "Engine 3 replaces naive IP caps with behavioral telemetry. "
                "On a 20,000-session temporal benchmark, it slashes office NAT false positives from 91.36 percent down to 0.96 percent, "
                "achieving 0.9981 ROC-AUC and safeguarding over 90 percent of sponsor funds."
            ),
        },
        {
            "id": "06_economics_embed",
            "text": (
                "Because all three models run client-side on static GitHub Pages, total operating cost is 15 cents per thousand monthly active users, "
                "against roughly 1,040 Ringgit in conservative projected net funds raised—over 1,500 times infrastructure ROI. "
                "Any shelter can embed FurGood in two lines of HTML. Fully open-source under MIT, with a reproducible Kaggle Notebook."
            ),
        },
    ]


def fmt_ass_time(sec: float) -> str:
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec % 60.0
    return f"{h}:{m:02d}:{s:05.2f}"


def wrap_sub(text: str, max_chars: int = 62) -> str:
    words = text.split()
    lines, cur = [], []
    for w in words:
        if sum(len(x) for x in cur) + len(cur) + len(w) > max_chars and cur:
            lines.append(" ".join(cur))
            cur = [w]
        else:
            cur.append(w)
    if cur:
        lines.append(" ".join(cur))
    return r"\N".join(lines[:3])


async def synth_scene_audio(scene_id: str, text: str):
    mp3_path = OUT_DIR / f"{scene_id}.mp3"
    comm = edge_tts.Communicate(text, VOICE, rate="+4%")
    boundaries = []
    with open(mp3_path, "wb") as f:
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                f.write(chunk["data"])
            elif chunk["type"] == "SentenceBoundary":
                boundaries.append({
                    "start": chunk["offset"] / 1e7,
                    "end": (chunk["offset"] + chunk["duration"]) / 1e7,
                    "text": chunk["text"],
                })
    r = subprocess.run(
        [FFPROBE, "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(mp3_path)],
        capture_output=True, text=True, check=True,
    )
    dur = float(r.stdout.strip())
    return mp3_path, dur, boundaries


def capture_live_frames():
    """Capture multiple interactive keyframe states per scene from live HTTPS GitHub Pages."""
    req = urllib.request.Request(f"http://127.0.0.1:9225/json/new?{LIVE_URL}", method="PUT")
    with urllib.request.urlopen(req, timeout=8) as r:
        tab = json.loads(r.read().decode())
    tab_id = tab["id"]
    ws = websocket.create_connection(tab["webSocketDebuggerUrl"], timeout=25, suppress_origin=True)
    cid = [1]

    def send(method, params=None):
        i = cid[0]
        cid[0] += 1
        ws.send(json.dumps({"id": i, "method": method, "params": params or {}}))
        while True:
            msg = json.loads(ws.recv())
            if msg.get("id") == i:
                return msg.get("result", {})

    def js(expr):
        r = send("Runtime.evaluate", {"expression": expr, "awaitPromise": True, "returnByValue": True})
        return r.get("result", {}).get("value")

    def snap(name):
        res = send("Page.captureScreenshot", {"format": "png"})
        p = OUT_DIR / f"{name}.png"
        p.write_bytes(base64.b64decode(res["data"]))
        return p

    try:
        send("Emulation.setDeviceMetricsOverride", {"width": 1280, "height": 720, "deviceScaleFactor": 1, "mobile": False})
        send("Page.navigate", {"url": LIVE_URL})
        time.sleep(5.0)

        frames = {}

        # Scene 1: EN -> BM -> 中文 -> EN feed showcase
        frames["01_problem_trilingual"] = []
        js("window.scrollTo(0, 0); if(window.setLang) setLang('en');")
        time.sleep(0.8)
        frames["01_problem_trilingual"].append(snap("s1_en"))
        js("if(window.setLang) setLang('bm');")
        time.sleep(0.8)
        frames["01_problem_trilingual"].append(snap("s1_bm"))
        js("if(window.setLang) setLang('zh');")
        time.sleep(0.8)
        frames["01_problem_trilingual"].append(snap("s1_zh"))
        js("if(window.setLang) setLang('en'); window.scrollTo(0, 260);")
        time.sleep(0.8)
        frames["01_problem_trilingual"].append(snap("s1_feed"))

        # Scene 2: Custom Engine 1 scorer + FPX/DuitNow modal
        frames["02_engine1_checkout"] = []
        js("window.scrollTo(0, 620);")
        time.sleep(0.6)
        frames["02_engine1_checkout"].append(snap("s2_scorer"))
        js("const btn = document.querySelector('#petGrid .btn'); if(btn) btn.click();")
        time.sleep(0.8)
        frames["02_engine1_checkout"].append(snap("s2_modal"))
        js("if(window.closeCheckout) closeCheckout();")
        time.sleep(0.4)

        # Scene 3: Tab 2 ONNX Distilled Inference + Shelter Twin match (Dog -> Cat)
        frames["03_engine2_distill_twin"] = []
        js("window.scrollTo(0, 0); document.querySelector('[data-tab=\"tab-studio\"]').click();")
        for _ in range(30):
            st = js("document.getElementById('onnxStatus')?.textContent || ''")
            if "ready" in (st or "").lower():
                break
            time.sleep(0.5)
        js("if(window.loadSamplePhoto) loadSamplePhoto(0);")
        time.sleep(2.2)
        frames["03_engine2_distill_twin"].append(snap("s3_dog_top"))
        js("window.scrollTo(0, 320);")
        time.sleep(0.7)
        frames["03_engine2_distill_twin"].append(snap("s3_dog_twin"))
        js("window.scrollTo(0, 0); if(window.loadSamplePhoto) loadSamplePhoto(6);")
        time.sleep(2.2)
        js("window.scrollTo(0, 320);")
        time.sleep(0.7)
        frames["03_engine2_distill_twin"].append(snap("s3_cat_twin"))

        # Scene 4: 3 PawCard Canvas themes (Teal -> Urgent Gold -> Malaysia Festive)
        frames["04_pawcard_themes"] = []
        js("window.scrollTo(0, 120);")
        time.sleep(0.5)
        for tid in ["teal", "amber", "festive"]:
            js(f"const sel = document.getElementById('cardTheme'); if(sel){{ sel.value='{tid}'; renderPawCard(); }}")
            time.sleep(0.7)
            frames["04_pawcard_themes"].append(snap(f"s4_theme_{tid}"))

        # Scene 5: Engine 3 Anti-Abuse Shield (NAT Human -> Stealth Bot)
        frames["05_engine3_shield"] = []
        js("window.scrollTo(0, 0); document.querySelector('[data-tab=\"tab-shield\"]').click();")
        time.sleep(0.8)
        js("const p = document.querySelectorAll('#tab-shield button'); if(p[0]) p[0].click();")
        time.sleep(0.8)
        frames["05_engine3_shield"].append(snap("s5_nat"))
        js("const p = document.querySelectorAll('#tab-shield button'); if(p[1]) p[1].click();")
        time.sleep(0.8)
        frames["05_engine3_shield"].append(snap("s5_bot"))

        # Scene 6: Tab 4 Unit Economics & 2-Line Embed
        frames["06_economics_embed"] = []
        js("window.scrollTo(0, 0); document.querySelector('[data-tab=\"tab-econ\"]').click();")
        time.sleep(0.8)
        frames["06_economics_embed"].append(snap("s6_econ_top"))
        js("window.scrollTo(0, 360);")
        time.sleep(0.8)
        frames["06_economics_embed"].append(snap("s6_embed"))

        return frames
    finally:
        ws.close()
        try:
            urllib.request.urlopen(f"http://127.0.0.1:9225/json/close/{tab_id}", timeout=5)
        except Exception:
            pass


def build_video():
    scenes = build_scenes()
    print("1. Capturing live interactive frames from HTTPS GitHub Pages...")
    frames_map = capture_live_frames()

    print("2. Synthesizing neural voiceover (edge-tts en-US-AndrewNeural)...")
    clip_paths = []
    ass_events = []
    cursor = 0.0

    for sc in scenes:
        mp3_path, dur, bounds = asyncio.run(synth_scene_audio(sc["id"], sc["text"]))
        scene_dur = dur + 0.45
        for b in bounds:
            st = cursor + b["start"]
            en = cursor + min(b["end"] + 0.15, scene_dur - 0.05)
            ass_events.append((st, en, wrap_sub(b["text"])))

        imgs = frames_map[sc["id"]]
        per_img = scene_dur / len(imgs)
        # Build per-scene video from its interactive keyframes (smooth animated slideshow)
        concat_txt = OUT_DIR / f"{sc['id']}_frames.txt"
        lines = []
        for idx, img in enumerate(imgs):
            lines.append(f"file '{img.resolve().as_posix()}'")
            lines.append(f"duration {per_img:.4f}")
        lines.append(f"file '{imgs[-1].resolve().as_posix()}'")
        concat_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")

        clip_mp4 = OUT_DIR / f"{sc['id']}.mp4"
        subprocess.run([
            FFMPEG, "-y",
            "-f", "concat", "-safe", "0", "-i", str(concat_txt),
            "-i", str(mp3_path),
            "-vf", "scale=1280:720:flags=lanczos,fps=30,format=yuv420p",
            "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "22",
            "-c:a", "aac", "-b:a", "128k", "-ar", "44100",
            "-t", f"{scene_dur:.3f}",
            str(clip_mp4),
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        clip_paths.append(clip_mp4)
        cursor += scene_dur
        print(f"  Scene {sc['id']}: {len(imgs)} interactive frames | {scene_dur:.2f}s")

    # Write broadcast-clean ASS subtitles
    ass_path = OUT_DIR / "subtitles.ass"
    ass_header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1280
PlayResY: 720
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Segoe UI,28,&H00FFFFFF,&H000000FF,&H00141414,&H96000000,1,0,0,0,100,100,0,0,3,2,0,2,48,48,26,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    ev_lines = [f"Dialogue: 0,{fmt_ass_time(st)},{fmt_ass_time(en)},Default,,0,0,0,,{txt}" for st, en, txt in ass_events]
    ass_path.write_text(ass_header + "\n".join(ev_lines) + "\n", encoding="utf-8")

    # Concat clips -> burn ASS subtitles
    master_concat = OUT_DIR / "master_concat.txt"
    master_concat.write_text("\n".join(f"file '{p.resolve().as_posix()}'" for p in clip_paths) + "\n", encoding="utf-8")
    raw_mp4 = OUT_DIR / "raw_combined.mp4"
    subprocess.run([
        FFMPEG, "-y", "-f", "concat", "-safe", "0", "-i", str(master_concat),
        "-c", "copy", str(raw_mp4),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # Escape Windows path for ffmpeg ass filter
    ass_esc = str(ass_path.resolve()).replace("\\", "/").replace(":", "\\:")
    subprocess.run([
        FFMPEG, "-y", "-i", str(raw_mp4),
        "-vf", f"ass='{ass_esc}'",
        "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "22",
        "-c:a", "copy", "-movflags", "+faststart",
        str(OUT_MP4),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    mb = OUT_MP4.stat().st_size / (1024 * 1024)
    print(f"\nDONE: {OUT_MP4} | {mb:.2f} MB | total={cursor:.1f}s ({cursor/60:.2f} min)")


if __name__ == "__main__":
    build_video()
