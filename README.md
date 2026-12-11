# FaceFusion Windows Studio

**简体中文** · [English](README.en.md)

Windows x64 本地图像处理工具，提供图片换脸、实验性换头，以及独立的视频换脸页面。项目源自对 [FaceFusion](https://github.com/facefusion/facefusion) 的二次开发，Windows 版从 [FaceFusionMac](https://github.com/ChensirJ/FaceFusionMac) 独立出来，不依赖 Mac 服务。它不是 FaceFusion 官方发行版。

> **这里发布的是源码，不是免安装包。** GitHub 的 **Code → Download ZIP** 只下载代码，不含 Python、FFmpeg 或模型，解压后不能直接双击 BAT 使用。

## 第一次用：有免安装测试包

1. 在 Windows 的 **设置 → 系统 → 关于 → 系统类型** 确认系统和处理器类型。本包以 Windows x64（64 位 Intel / AMD）为目标；不是 32 位或原生 ARM64 版。
2. 如果已经拿到 `FaceFusionWindows-x64-BAT-VideoStudio-Preview.zip`，右键 → **全部解压缩**，解压到本地磁盘，例如 `C:\FaceFusionWindows`。不要在压缩包预览窗口运行，也不要单独复制 BAT。
3. 打开解压后的文件夹，双击 `Start-FaceFusion.bat`。便携包自带运行环境，不依赖系统 Python、旧 EXE 或之前的缓存。启动时出现命令行窗口是正常的；报错时请复制窗口里的文字。
4. 更详细的操作也可查看包内 [使用说明.txt](使用说明.txt)。本次没有把约 6.5 GiB 的测试包当作 GitHub Release 上传。

## 参考图和目标有什么区别？

**参考图**决定用谁的脸；**目标**决定把脸换到哪张照片或哪个视频里。建议第一次用光线清楚、主体单一的照片，并先用自己拍摄或已获授权的素材。

| 你想做什么 | 操作 | 结果怎么保存 |
| --- | --- | --- |
| 图片换脸 | 打开 **图片工坊**，选参考图和目标照片，点击 **换脸**。主要替换脸部，不走整头生成。 | 看右侧结果，再点 **导出**。 |
| 图片换头 | 同样选两张照片，点击 **换头**。会尝试替换更大范围，包括头发，并把结果融合到目标图。 | 生成完成后点 **导出**。这是实验功能，CPU 上可能需要数分钟或更久。 |
| 视频换脸 | 打开 **视频工坊**，参考仍选照片，目标选视频。看到首帧后点 **视频换脸**，选择另存位置。 | 处理结束后到所选位置打开 MP4。首帧只是预览，不是播放器。 |

视频逐帧处理最大的脸；无人脸的帧保持原画面。输出优先复制第一条音轨，必要时转为 AAC。多人视频不保证始终追踪同一人；建议先用几秒钟的恒定帧率视频测试，可变帧率和长视频尚未充分验收。

## 从源码运行（需要自己准备环境）

在 Windows 解压或克隆仓库后，打开仓库目录，在资源管理器地址栏输入 `powershell` 并回车。安装 64 位 Python 后，逐行执行：

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-cpu.txt
```

把以下已有授权的模型文件放到仓库根目录的 `Models\` 下，文件名要一致：

- `yunet_2023_mar.onnx`：检测脸部；
- `arcface_w600k_r50.onnx`：提取参考脸的特征；
- `hyperswap_1a_256.onnx`：执行换脸。

然后启动：

```powershell
.\.venv\Scripts\python.exe studio_qt.py
```

- **视频换脸**还需要支持 `libx264` 的 FFmpeg。把 `ffmpeg.exe` 放在 `video-engine\` 下，或把它加入 PATH。可用 `ffmpeg -version` 检查 PATH 安装。
- **图片换头**另外需要 `Models/bisenet_resnet_34.onnx`、`head-engine/sd-cli.exe`（支持对应模型的 stable-diffusion.cpp x64 CPU 构建及其所需 DLL）、`HeadRuntime/head-swap.safetensors`，以及放在 `GGUF/` 下的 `flux-2-klein-4b-Q4_0.gguf`、`Qwen3-4B-Q4_K_M.gguf`、`flux2-vae.safetensors`。程序不自动下载；这些文件缺失时可先测试普通换脸。
- `Start-FaceFusion.bat` 和 `portable_studio.py` 专用于已组装的便携包。源码运行用上面的 Python 命令，不用 BAT。

## 常见问题

- **双击没反应？** 先确认下载的是完整便携包，而不是 GitHub 源码 ZIP。已完整解压仍失败时，从解压目录的命令提示符执行 `Start-FaceFusion.bat --self-test`，复制输出；不要关闭系统安全防护。
- **模型找不到？** 检查 `Models` 与启动文件处于同一级，且模型没有多套一层目录或多出文件后缀。
- **换头为什么慢？** 换头需要生成再融合，不是直接替换脸部。CPU、内存、虚拟机和磁盘都会影响耗时。要快速预览，请先用普通换脸。
- **GTX 1060 能加速吗？** 本版图形界面按 CPU 路径交付，不需要 NVIDIA 显卡；CUDA 和 GTX 1060 没有做本版实机验收。
- **Windows ARM 能用吗？** 早期视频后端曾在 Windows 11 ARM 的 x64 模拟环境跑通短样例。新版分栏界面已在 macOS 上验证测试视频导出；最终便携包尚未在 Intel/AMD Windows 实机验证。不要把这些记录理解为原生 ARM64 支持或完整兼容认证。

报告问题时请附上 Windows 版本、系统类型、使用的入口、具体操作和报错文字；无需上传私人素材。

## 署名与许可

Windows 项目代码见 [LICENSE](LICENSE)。上游 [FaceFusion](https://github.com/facefusion/facefusion/blob/master/LICENSE.md)、[PyQt6](https://www.riverbankcomputing.com/software/pyqt/)、[FFmpeg](https://ffmpeg.org/legal.html)、[stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) 和模型各自适用其许可证。这里不分发第三方模型、运行时或测试照片。仅使用有权处理的素材；分享合成结果时请明确其经过编辑。
