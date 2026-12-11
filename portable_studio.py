"""Start bundled Qt; --self-test verifies UI and native engine loading."""
import os
import subprocess
import sys
from pathlib import Path
bundle=Path(__file__).resolve().parent
root=bundle/"python"
qt=root/"Lib"/"site-packages"/"PyQt6"/"Qt6"
dll_dirs=[os.add_dll_directory(str(p)) for p in (root,root/"DLLs",qt/"bin")]
os.environ["QT_PLUGIN_PATH"]=str(qt/"plugins")
os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"]=str(qt/"plugins"/"platforms")
os.environ["QT_QPA_PLATFORM"]="offscreen" if "--self-test" in sys.argv else "windows"
from studio_qt import main
if "--self-test" not in sys.argv:
    sys.exit(main())
from PyQt6.QtWidgets import QApplication
from studio_qt import Studio
import onnxruntime as ort
import cv2
from head_swap import merge_head
app=QApplication([])
win=Studio()
assert win.head_ready
assert win.start_head.text()=="换头"
for p in [bundle/"Models"/"bisenet_resnet_34.onnx",bundle/"HeadRuntime"/"head-swap.safetensors",
          *[bundle/"GGUF"/n for n in ("flux-2-klein-4b-Q4_0.gguf","Qwen3-4B-Q4_K_M.gguf","flux2-vae.safetensors")]]:
    assert p.is_file(),p
subprocess.run([str(bundle/"head-engine"/"sd-cli.exe"),"--help"],stdout=subprocess.DEVNULL,stderr=subprocess.STDOUT,check=True,timeout=30)
assert win.start_video.text()=="视频换脸"
import video_swap
subprocess.run([str(bundle/"video-engine"/"ffmpeg.exe"),"-version"],
               stdout=subprocess.DEVNULL,stderr=subprocess.STDOUT,check=True,timeout=30)
print("PASS: Qt, bundled x64 CPU engine, FFmpeg, ONNX Runtime and model paths")
