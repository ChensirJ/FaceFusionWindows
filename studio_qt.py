"""PyQt6 desktop UI for the offline CPU photo swap engine."""
import sys
import shutil
import tempfile
from pathlib import Path

import cv2
from PyQt6.QtCore import Qt, QObject, QRectF, QRunnable, QThreadPool, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter, QPainterPath, QPixmap
from PyQt6.QtWidgets import (
    QApplication, QFileDialog, QFrame, QHBoxLayout, QLabel, QMainWindow,
    QMessageBox, QProgressBar, QPushButton, QSizePolicy, QTabWidget, QVBoxLayout, QWidget,
)

from photo_swap import read, save, swap

STYLE = """
QMainWindow, QWidget#root {background:#101218;color:#eef0f7;}
QLabel {color:#eef0f7;}
QTabWidget::pane {border:0;}
QTabBar::tab {background:#242a38;color:#a7adc1;padding:9px 22px;border-radius:7px;margin-right:6px;}
QTabBar::tab:selected {background:#392e61;color:#fff;}
QLabel#brand {color:#a99af8;font-size:12px;font-weight:700;}
QLabel#title {font-size:30px;font-weight:700;}
QLabel#meta {color:#a7adc1;font-size:12px;}
QLabel#cardTitle {font-size:15px;font-weight:600;}
QLabel#pill {color:#c4b8ff;background:#27213f;border:1px solid #44376b;
  border-radius:13px;padding:4px 12px;font-size:12px;font-weight:600;}
QFrame#card, QFrame#toolbar {background:#181c26;border:1px solid #2c3241;border-radius:13px;}
QPushButton {background:#242a38;color:#e9ebf4;border:1px solid #363d50;
  border-radius:8px;padding:8px 14px;min-height:18px;font-weight:600;}
QPushButton:hover {background:#30374a;border-color:#5d507f;}
QPushButton:disabled {color:#727b91;background:#1c202a;border-color:#2c3241;}
QPushButton#primary {background:#7558e7;color:#fff;border-color:#947df9;padding:9px 24px;}
QPushButton#primary:hover {background:#866af2;}
QPushButton#primary:disabled {background:#2b2541;border-color:#3b325a;color:#8980a3;}
QPushButton:checked {background:#392e61;border-color:#6e59a8;color:#eee9ff;}
QProgressBar {background:#202638;border:0;border-radius:2px;max-height:4px;}
QProgressBar::chunk {background:#9d87ff;border-radius:2px;}
"""


def label(text, role=None):
    item = QLabel(text)
    if role:
        item.setObjectName(role)
    item.setTextFormat(Qt.TextFormat.PlainText)
    return item


class Preview(QWidget):
    file_dropped = pyqtSignal(str)

    def __init__(self, hint, drop=False):
        super().__init__()
        self.hint = hint
        self.pixmap = QPixmap()
        self.setAcceptDrops(drop)
        self.setMinimumSize(140, 100)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def show_image(self, image=None):
        if image is None:
            self.pixmap = QPixmap()
        else:
            h, w = image.shape[:2]
            ratio = min(1., 1800 / max(h, w))
            small = cv2.resize(image, (max(1, round(w*ratio)), max(1, round(h*ratio))),
                               interpolation=cv2.INTER_AREA) if ratio < 1 else image
            small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            qimage = QImage(small.data, small.shape[1], small.shape[0], small.strides[0],
                            QImage.Format.Format_RGB888)
            self.pixmap = QPixmap.fromImage(qimage.copy())
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHints(QPainter.RenderHint.Antialiasing |
                         QPainter.RenderHint.SmoothPixmapTransform)
        frame = QRectF(self.rect()).adjusted(.5, .5, -.5, -.5)
        clip = QPainterPath()
        clip.addRoundedRect(frame, 9, 9)
        p.setClipPath(clip)
        p.fillRect(frame, QColor("#0e1016"))
        if self.pixmap.isNull():
            p.setPen(QColor("#8e97b0"))
            p.drawText(frame, Qt.AlignmentFlag.AlignCenter, self.hint)
            return
        scale = min(frame.width()/self.pixmap.width(), frame.height()/self.pixmap.height())
        w, h = self.pixmap.width()*scale, self.pixmap.height()*scale
        dest = QRectF((self.width()-w)/2, (self.height()-h)/2, w, h)
        p.drawPixmap(dest, self.pixmap, QRectF(self.pixmap.rect()))

    def dragEnterEvent(self, event):
        urls = event.mimeData().urls()
        if len(urls) == 1 and urls[0].isLocalFile():
            event.acceptProposedAction()

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        if len(urls) == 1 and urls[0].isLocalFile():
            self.file_dropped.emit(urls[0].toLocalFile())
            event.acceptProposedAction()


class JobSignals(QObject):
    success = pyqtSignal(object)
    failure = pyqtSignal(str)


class SwapJob(QRunnable):
    def __init__(self, reference, target, models, head=False):
        super().__init__()
        self.inputs = reference, target, models
        self.signals = JobSignals()
        self.head = head

    def run(self):
        try:
            if self.head:
                from head_swap import head_swap
                root = Path(__file__).resolve().parent
                with tempfile.TemporaryDirectory(prefix="FaceFusionHeadUI-") as tmp:
                    result = head_swap(*self.inputs, root/"GGUF", root/"HeadRuntime"/"head-swap.safetensors",
                                       gguf_cli=root/"head-engine"/"sd-cli.exe",
                                       log=Path(tmp)/"generation.log", profile="compact")
            else:
                result, _ = swap(*self.inputs, backend="cpu")
        except Exception as exc:
            self.signals.failure.emit(str(exc))
        else:
            self.signals.success.emit(result)


class VideoJob(QRunnable):
    def __init__(self, image, input_path, output_path, models, ffmpeg):
        super().__init__()
        self.signals = JobSignals()
        self.args = image, input_path, output_path, models
        self.ffmpeg = ffmpeg

    def run(self):
        from video_swap import video_swap
        try:
            count, changed = video_swap(*self.args, ffmpeg=self.ffmpeg)
        except Exception as exc:
            self.signals.failure.emit(str(exc))
        else:
            self.signals.success.emit((count, changed))


class Studio(QMainWindow):
    def __init__(self, models=None):
        super().__init__()
        self.models = Path(models or Path(__file__).resolve().parent / "Models")
        self.images = {}
        self.video_reference = self.video_target = None
        self.job = None
        bundle = Path(__file__).resolve().parent
        self.head_ready = (bundle/"head-engine"/"sd-cli.exe").is_file()
        self.result_mode = "换脸"
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self.setWindowTitle("FaceFusion Studio · 图片工坊")
        self.resize(1120, 745)
        self.setMinimumSize(830, 600)
        root = QWidget()
        root.setObjectName("root")
        layout = QVBoxLayout(root)
        layout.setContentsMargins(24, 20, 24, 18)
        layout.setSpacing(14)
        self.setCentralWidget(root)

        header = QHBoxLayout()
        heading = QVBoxLayout()
        heading.setSpacing(3)
        heading.addWidget(label("FACEFUSION STUDIO  /  WINDOWS", "brand"))
        heading.addWidget(label("影像工坊", "title"))
        heading.addWidget(label("图片与视频分别处理，结果在本机导出。", "meta"))
        header.addLayout(heading)
        header.addStretch()
        header.addWidget(label("CPU  ·  本地离线", "pill"), alignment=Qt.AlignmentFlag.AlignTop)
        layout.addLayout(header)

        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, 1)
        photo = QWidget()
        self.tabs.addTab(photo, "图片工坊")
        layout = QVBoxLayout(photo)
        layout.setContentsMargins(0, 12, 0, 0)
        workspace = QHBoxLayout()
        workspace.setSpacing(14)
        inputs = QVBoxLayout()
        inputs.setSpacing(12)
        self.cards = {}
        self.selectors = []
        for key, index, title, hint in (
            ("reference", "01", "参考图", "拖入一张参考照片"),
            ("target", "02", "目标图", "拖入要处理的照片"),
        ):
            card, content, preview, detail = self.card(f"{index}   {title}", hint, drop=True)
            self.cards[key] = preview, detail
            preview.file_dropped.connect(lambda name, k=key: self.load(k, name))
            choose = QPushButton("选择图片")
            choose.clicked.connect(lambda _, k=key: self.choose(k))
            self.selectors.append(choose)
            content.addWidget(choose)
            inputs.addWidget(card, 1)
        workspace.addLayout(inputs, 3)
        card, content, preview, detail = self.card("03   处理结果", "完成换脸后，结果会显示在这里")
        self.cards["result"] = preview, detail
        self.compare = QPushButton("对比原图")
        self.compare.setCheckable(True)
        self.compare.setEnabled(False)
        self.compare.toggled.connect(self.show_result)
        content.addWidget(self.compare, alignment=Qt.AlignmentFlag.AlignRight)
        workspace.addWidget(card, 7)
        layout.addLayout(workspace, 1)

        bar = QFrame()
        bar.setObjectName("toolbar")
        commands = QHBoxLayout(bar)
        commands.setContentsMargins(14, 11, 14, 11)
        self.status = label("等待参考图和目标图", "meta")
        commands.addWidget(self.status, 1)
        self.export = QPushButton("导出图片")
        self.export.clicked.connect(self.save_dialog)
        commands.addWidget(self.export)
        self.start = QPushButton("开始换脸")
        self.start.setObjectName("primary")
        self.start.clicked.connect(lambda: self.run_swap())
        self.start_head = QPushButton("换头")
        self.start_head.clicked.connect(lambda: self.run_swap(head=True))
        if self.head_ready:
            commands.addWidget(self.start_head)
        commands.addWidget(self.start)
        layout.addWidget(bar)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setRange(0, 0)
        self.progress.hide()
        layout.addWidget(self.progress)
        self.build_video_page()
        self.refresh()

    def build_video_page(self):
        page = QWidget()
        self.tabs.addTab(page, "视频工坊")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 12, 0, 0)
        row = QHBoxLayout()
        self.video_cards = {}
        for kind, title, hint, button_text in (
            ("reference", "01   参考图", "拖入一张参考照片", "选择图片"),
            ("target", "02   目标视频", "拖入一段目标视频", "选择视频"),
        ):
            card, content, preview, detail = self.card(title, hint, drop=True)
            self.video_cards[kind] = preview, detail
            preview.file_dropped.connect(lambda path, key=kind: self.load_video_input(key, path))
            btn = QPushButton(button_text)
            btn.clicked.connect(lambda _, key=kind: self.choose_video_input(key))
            content.addWidget(btn)
            self.selectors.append(btn)
            row.addWidget(card, 1 if kind == "reference" else 2)
        layout.addLayout(row, 1)
        bar = QFrame()
        bar.setObjectName("toolbar")
        controls = QHBoxLayout(bar)
        self.video_status = label("添加参考图和目标视频", "meta")
        controls.addWidget(self.video_status, 1)
        self.start_video = QPushButton("视频换脸")
        self.start_video.setObjectName("primary")
        self.start_video.clicked.connect(self.run_video)
        controls.addWidget(self.start_video)
        layout.addWidget(bar)
        self.video_progress = QProgressBar()
        self.video_progress.setTextVisible(False)
        self.video_progress.setRange(0, 0)
        layout.addWidget(self.video_progress)

    def choose_video_input(self, key):
        if key == "reference":
            filters = "图片 (*.png *.jpg *.jpeg *.webp *.bmp)"
            title = "选择参考照片"
        else:
            filters = "视频 (*.mp4 *.mov *.mkv *.avi *.m4v *.webm)"
            title = "选择目标视频"
        name, _ = QFileDialog.getOpenFileName(self, title, "", filters)
        if name:
            self.load_video_input(key, name)

    def load_video_input(self, key, name):
        if self.job:
            return
        try:
            if key == "reference":
                image = read(name)
                self.video_reference = image
                info = f"{image.shape[1]} × {image.shape[0]}"
            else:
                if Path(name).suffix.lower() not in {".mp4",".mov",".mkv",".avi",".m4v",".webm"}:
                    raise ValueError("请选择视频文件，而不是图片。")
                cap = cv2.VideoCapture(str(name))
                try:
                    ok, image = cap.read()
                finally:
                    cap.release()
                if not ok or image is None:
                    raise ValueError("无法读取视频首帧")
                self.video_target = name
                info = f"视频首帧  ·  {image.shape[1]} × {image.shape[0]}"
            preview, detail = self.video_cards[key]
            preview.show_image(image)
            detail.setText(info)
            detail.setToolTip(Path(name).name)
            self.video_status.setText("可以开始视频换脸" if self.video_target and self.video_reference is not None
                                      else "还需要参考图或目标视频")
            self.refresh()
        except Exception as exc:
            QMessageBox.warning(self, "载入失败", str(exc))

    @staticmethod
    def card(title, hint, drop=False):
        frame = QFrame()
        frame.setObjectName("card")
        content = QVBoxLayout(frame)
        content.setContentsMargins(13, 11, 13, 11)
        content.setSpacing(8)
        content.addWidget(label(title, "cardTitle"))
        preview = Preview(hint, drop)
        content.addWidget(preview, 1)
        detail = label("尚未选择" if drop else "保持目标图原始尺寸", "meta")
        content.addWidget(detail)
        return frame, content, preview, detail

    def choose(self, key):
        name, _ = QFileDialog.getOpenFileName(
            self, "选择图片", "", "图片 (*.png *.jpg *.jpeg *.webp *.bmp)")
        if name:
            self.load(key, name)

    def load(self, key, name):
        if self.job:
            return
        try:
            image = read(name)
            self.cards[key][0].show_image(image)
        except Exception as exc:
            QMessageBox.warning(self, "读取图片失败", str(exc))
            return
        self.images[key] = image
        _, detail = self.cards[key]
        detail.setText(f"{image.shape[1]} × {image.shape[0]}")
        detail.setToolTip(Path(name).name)
        self.images.pop("result", None)
        self.compare.setChecked(False)
        self.show_result()
        self.status.setText("两张照片已就绪" if all(k in self.images for k in ("reference", "target"))
                            else "还需要另一张照片")
        self.refresh()

    def refresh(self):
        busy = self.job is not None
        ready = all(k in self.images for k in ("reference", "target"))
        done = "result" in self.images
        self.start.setEnabled(ready and not busy)
        self.start_head.setEnabled(ready and not busy and self.head_ready)
        self.start_video.setEnabled(self.video_reference is not None and bool(self.video_target) and not busy)
        self.export.setEnabled(done and not busy)
        self.compare.setEnabled(done and not busy)
        for button in self.selectors:
            button.setEnabled(not busy)
        self.progress.setVisible(busy and self.job_mode != "视频换脸")
        self.video_progress.setVisible(busy and self.job_mode == "视频换脸")

    def run_swap(self, head=False):
        if self.job or not self.start.isEnabled() or (head and not self.head_ready):
            return
        self.job = SwapJob(self.images["reference"], self.images["target"], self.models, head=head)
        self.job_mode = "换头" if head else "换脸"
        self.job.signals.success.connect(self.finished)
        self.job.signals.failure.connect(self.failed)
        self.status.setText(f"CPU 正在{self.job_mode}…")
        self.refresh()
        self.pool.start(self.job)

    def run_video(self):
        if self.job or self.video_reference is None or not self.video_target:
            return
        bundled = Path(__file__).resolve().parent / "video-engine" / "ffmpeg.exe"
        ffmpeg = str(bundled) if bundled.is_file() else shutil.which("ffmpeg")
        if not ffmpeg:
            QMessageBox.warning(self, "视频换脸", "此测试环境没有 FFmpeg，无法编码视频。")
            return
        output, _ = QFileDialog.getSaveFileName(self, "导出视频", "FaceFusion-Video.mp4", "MP4 (*.mp4)")
        if not output:
            return
        if not Path(output).suffix:
            output += ".mp4"
        self.job_mode = "视频换脸"
        self.job = VideoJob(self.video_reference, self.video_target, output, self.models, ffmpeg)
        self.job.signals.failure.connect(self.failed)
        self.job.signals.success.connect(self.video_finished)
        self.video_status.setText("CPU 正在处理视频…")
        self.refresh()
        self.pool.start(self.job)

    def video_finished(self, result):
        self.job = None
        count, changed = result
        self.video_status.setText(f"视频已导出 · {changed}/{count} 帧已换脸")
        self.refresh()

    def show_result(self, original=False):
        image = self.images.get("target" if original else "result")
        preview, detail = self.cards["result"]
        preview.show_image(image)
        detail.setText("保持目标图原始尺寸" if image is None else
                       f"{'目标原图' if original else self.result_mode + '结果'}  ·  {image.shape[1]} × {image.shape[0]}")

    def finished(self, result):
        self.job = None
        self.images["result"] = result
        self.result_mode = self.job_mode
        self.compare.setChecked(False)
        self.show_result()
        self.status.setText(f"{self.result_mode}完成，可以对比或导出")
        self.refresh()

    def failed(self, message):
        self.job = None
        status = self.video_status if self.job_mode == "视频换脸" else self.status
        status.setText(f"{self.job_mode}失败")
        self.refresh()
        QMessageBox.warning(self, f"{self.job_mode}失败", message)

    def save_dialog(self):
        name, pattern = QFileDialog.getSaveFileName(
            self, "导出图片", "FaceFusion-Result.png", "PNG (*.png);;JPEG (*.jpg)")
        if not name:
            return
        if not Path(name).suffix:
            name += ".jpg" if pattern.startswith("JPEG") else ".png"
        try:
            save(name, self.images["result"])
            self.status.setText("图片已导出")
        except Exception as exc:
            QMessageBox.warning(self, "导出失败", str(exc))

    def closeEvent(self, event):
        if self.job:
            event.ignore()
        else:
            super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    window = Studio()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
