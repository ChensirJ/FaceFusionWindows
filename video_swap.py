"""CPU video preview: reuse ONNX sessions, swap frames and mux original audio."""
import argparse
import math
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import cv2
from photo_swap import NoFaceError, prepare_swap, read


def video_swap(reference, target, output, models, *, ffmpeg="ffmpeg", progress=None):
    target, output = Path(target).resolve(), Path(output).resolve()
    if output.suffix.lower() != ".mp4" or target == output:
        raise ValueError("请选择不同于输入文件的 MP4 输出")
    launch = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
    cap = cv2.VideoCapture(str(target))
    try:
        if not cap.isOpened():
            raise ValueError("无法打开目标视频")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("无法确定目标视频帧率")
        total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        apply, finish = prepare_swap(reference, models, backend="cpu")
        ok, frame = cap.read()
        if not ok:
            finish()
            raise ValueError("目标视频没有可读取的画面")
        h, w = frame.shape[:2]
        with TemporaryDirectory(prefix="FaceFusionVideo-", dir=output.parent) as folder:
            tmp = Path(folder)
            encoded = tmp / "encoded.mp4"
            settings = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
            cmd = settings + ["-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                              "-r", f"{fps:.10g}", "-i", "pipe:0", "-an",
                              "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264",
                              "-preset", "fast", "-pix_fmt", "yuv420p", str(encoded)]
            count = changed = 0
            with (tmp/"ffmpeg.log").open("wb") as log:
                proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=log, **launch)
                try:
                    while ok:
                        if frame.shape[:2] != (h, w):
                            raise ValueError("暂不支持片内分辨率变化")
                        try:
                            rendered = apply(frame)
                            changed += 1
                        except NoFaceError:
                            rendered = frame
                        proc.stdin.write(rendered.tobytes())
                        count += 1
                        if progress:
                            progress(count, total)
                        ok, frame = cap.read()
                    proc.stdin.close()
                    if proc.wait():
                        raise RuntimeError("视频编码失败：" + (tmp/"ffmpeg.log").read_text(errors="replace"))
                except BrokenPipeError as exc:
                    proc.wait()
                    raise RuntimeError("视频编码中断：" + (tmp/"ffmpeg.log").read_text(errors="replace")) from exc
                finally:
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait()
                    finish()
            # Preserve the original audio when MP4 accepts its codec.
            muxed = tmp/"final.mp4"
            base = settings + ["-i", str(encoded), "-i", str(target), "-map", "0:v:0",
                               "-map", "1:a:0?", "-c:v", "copy"]
            copied = subprocess.run(base + ["-c:a", "copy", "-movflags", "+faststart", str(muxed)],
                                    stderr=subprocess.PIPE, **launch)
            if copied.returncode:
                subprocess.run(base + ["-c:a", "aac", "-movflags", "+faststart", str(muxed)], check=True, **launch)
            muxed.replace(output)
        return count, changed
    finally:
        cap.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "target", "output", "models"):
        parser.add_argument("--"+name, required=True, type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    a = parser.parse_args()
    try:
        frames, swapped = video_swap(read(a.reference), a.target, a.output, a.models, ffmpeg=a.ffmpeg)
        print(f"视频已导出：{frames} 帧，换脸 {swapped} 帧")
    except Exception as exc:
        parser.exit(1, f"视频换脸失败：{exc}\n")


if __name__ == "__main__":
    main()
