# FaceFusion Windows Studio

[简体中文](README.md) · **English**

A local Windows x64 photo and video face-swap app with experimental photo head replacement. This independent Windows port of [FaceFusionMac](https://github.com/ChensirJ/FaceFusionMac) grew out of work based on [FaceFusion](https://github.com/facefusion/facefusion). It is not an official FaceFusion release and does not require a Mac service.

> **This repository contains source code, not the portable app.** GitHub’s **Code → Download ZIP** does not include Python, FFmpeg, or model weights. Double-clicking the BAT in the source ZIP will not launch the app.

## Getting started with an existing portable package

1. Open **Settings → System → About → System type**. The package targets Windows x64 (64-bit Intel or AMD), not 32-bit Windows or native ARM64.
2. If you already have `FaceFusionWindows-x64-BAT-VideoStudio-Preview.zip`, right-click it, choose **Extract All**, and pick a local folder such as `C:\FaceFusionWindows`. Do not launch it from inside the ZIP preview or move the BAT by itself.
3. Open the extracted folder and double-click `Start-FaceFusion.bat`. The portable package uses its own Python and does not need an older launcher or its cache. A console window is normal. Copy its error text if startup fails.
4. The ZIP also includes a Chinese [quick-start guide](使用说明.txt). The roughly 6.5 GiB preview is not uploaded as a GitHub Release here.

## Which file goes where?

The **reference** supplies the face. The **target** supplies the original photo or video you want to edit. Start with a well-lit photo showing one person, and only use media you have permission to edit.

| Task | Steps | Saving the result |
| --- | --- | --- |
| Photo face swap | Open **图片工坊** (Photo Studio), select a reference and target photo, then click **换脸** (Face Swap). | Preview the output and click **导出** (Export). |
| Photo head swap | Select two photos and click **换头** (Head Swap). The app attempts to replace a larger area, including hair, and composite it into the target. | Click **导出** when finished. This feature is experimental and can take several minutes or longer on CPU. |
| Video face swap | Open **视频工坊** (Video Studio). Select a reference **photo** and a target **video**, then click **视频换脸** (Video Face Swap) and choose an output path. | Open the saved MP4 after processing. The first-frame preview is not a video player. |

Video processing selects the largest detected face per frame and leaves frames with no detected face unchanged. The first audio track is copied when possible, with AAC as a fallback. It is not designed to reliably track the same person in a crowd. Start with a short, constant-frame-rate clip; long and variable-frame-rate videos are not fully validated.

## Running from source

Install 64-bit Python. Open the extracted or cloned repository in File Explorer, type `powershell` into the address bar, and press Enter. Run the following lines:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-cpu.txt
```

Create a `Models\` folder in the repository root and supply compatible weights you are licensed to use. File names must match:

- `yunet_2023_mar.onnx` — face detection;
- `arcface_w600k_r50.onnx` — reference face features;
- `hyperswap_1a_256.onnx` — face swapping.

Launch the app:

```powershell
.\.venv\Scripts\python.exe studio_qt.py
```

- **Video face swap** also needs FFmpeg with `libx264`. Put `ffmpeg.exe` in `video-engine\` or add it to PATH. Use `ffmpeg -version` to check a PATH installation.
- **Photo head swap** also needs `Models/bisenet_resnet_34.onnx`, a compatible x64 CPU stable-diffusion.cpp build at `head-engine/sd-cli.exe` plus its required DLLs, `HeadRuntime/head-swap.safetensors`, and these files in `GGUF/`: `flux-2-klein-4b-Q4_0.gguf`, `Qwen3-4B-Q4_K_M.gguf`, and `flux2-vae.safetensors`. The app does not download them automatically. You can try ordinary face swap first.
- `Start-FaceFusion.bat` and `portable_studio.py` are for the assembled portable layout. Use the Python command above when running from source.

## Troubleshooting and compatibility

- **Nothing happens after double-clicking?** Verify that you have extracted the full portable package, not GitHub’s source ZIP. Run `Start-FaceFusion.bat --self-test` from Command Prompt in the extracted folder and copy its output. Do not disable system security features.
- **Missing model?** Check that `Models` is next to the launcher and that filenames do not have an extra extension or a nested folder.
- **Why is head swap slow?** It generates and blends a larger image region. CPU speed, memory, storage, and virtualization affect runtime. Use regular face swap for quick tests.
- **Does it use my GTX 1060?** This GUI preview uses CPU; it does not require NVIDIA hardware. CUDA and GTX 1060 have not been validated for this release.
- **Does it work on Windows ARM?** A short clip was processed by the earlier video backend under x64 emulation on Windows 11 ARM. The new tabbed UI exported a test video on macOS, but the final portable package has not been tested on physical Intel/AMD Windows hardware. These are smoke tests, not native ARM64 support or broad compatibility guarantees.

When reporting an issue, include your Windows version, system type, launch method, steps, and error text. Do not attach confidential images.

## Credits and licensing

See [LICENSE](LICENSE) for this project’s Windows code. Upstream [FaceFusion](https://github.com/facefusion/facefusion/blob/master/LICENSE.md), [PyQt6](https://www.riverbankcomputing.com/software/pyqt/), [FFmpeg](https://ffmpeg.org/legal.html), [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp), and model weights have separate terms. Third-party binaries, weights, and test photos are not included. Use media you have permission to edit and disclose edits when sharing synthetic results.
