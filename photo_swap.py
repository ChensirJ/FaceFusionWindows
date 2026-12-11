"""Offline YuNet / ArcFace / HyperSwap 1A single-face photo pipeline."""
from pathlib import Path
import argparse
import cv2
import numpy as np

ARC = np.array([[.34191607,.46157411],[.65653393,.45983393],[.500225,.64050536],
                [.37097589,.82469196],[.63151696,.82325089]], np.float32)
SWAP = np.array([[.36167656,.40387734],[.63696719,.40235469],[.50019687,.56044219],
                 [.38710391,.72160547],[.61507734,.72034453]], np.float32)


def read(path):
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"图片无法读取：{path}")
    return img


def save(path, img):
    ext = Path(path).suffix.lower()
    if ext not in (".png", ".jpg", ".jpeg"):
        raise ValueError("请选择 PNG 或 JPEG 输出")
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise ValueError("图片编码失败")
    buf.tofile(path)


class NoFaceError(ValueError):
    pass


def points(detector, image):
    h, w = image.shape[:2]
    size = 640
    scale = size / max(w, h)
    sw, sh = max(1, round(w*scale)), max(1, round(h*scale))
    canvas = np.zeros((size, size, 3), np.uint8)
    canvas[:sh, :sw] = cv2.resize(image, (sw, sh))
    outputs = detector.run(None, {detector.get_inputs()[0].name:
                                   np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32)})
    boxes, scores, landmarks = [], [], []
    if len(outputs) != 12:
        raise ValueError("需要固定 640×640 的 YuNet 2023 模型")
    for i, stride in enumerate((8, 16, 32)):
        score = np.sqrt(np.clip(outputs[i][0, :, 0], 0, 1) *
                        np.clip(outputs[i+3][0, :, 0], 0, 1))
        for idx in np.flatnonzero(score >= .75):
            row, col = divmod(int(idx), size//stride)
            cell = np.array((col, row))
            box = outputs[i+6][0, idx]
            x, y = (box[:2] + cell) * stride
            bw, bh = np.exp(np.clip(box[2:], -12, 8)) * stride
            if not (0 <= x < sw and 0 <= y < sh):
                continue
            boxes.append([float(x-bw/2), float(y-bh/2), float(bw), float(bh)])
            scores.append(float(score[idx]))
            landmarks.append((outputs[i+9][0, idx].reshape(5, 2)+cell)*stride)
    keep = cv2.dnn.NMSBoxes(boxes, scores, .74, .4)
    if not len(keep):
        raise NoFaceError("未检测到人脸")
    best = max(np.asarray(keep).reshape(-1), key=lambda j: boxes[j][2]*boxes[j][3])
    anchors = landmarks[best].astype(np.float32)
    if anchors[0, 0] > anchors[1, 0]:
        anchors[[0, 1]] = anchors[[1, 0]]
    if anchors[3, 0] > anchors[4, 0]:
        anchors[[3, 4]] = anchors[[4, 3]]
    return anchors * np.array([w/sw, h/sh], np.float32)


def aligned(image, anchors, template, size):
    matrix, _ = cv2.estimateAffinePartial2D(anchors, template*size, method=cv2.LMEDS)
    if matrix is None or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix[:, :2])) < 1e-8:
        raise ValueError("无法对齐人脸")
    return cv2.warpAffine(image, matrix, (size, size), borderMode=cv2.BORDER_REPLICATE), matrix


def tensor(image):
    return np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1)[None],
                                dtype=np.float32) / 127.5 - 1.


def session(ort, path, backend, device, profile):
    options = ort.SessionOptions()
    if profile is not None:
        options.enable_profiling = True
        options.profile_file_prefix = str(profile)
    providers = [("CUDAExecutionProvider", {"device_id": device,
                  "cudnn_conv_algo_search": "HEURISTIC", "arena_extend_strategy": "kSameAsRequested"})] if backend == "cuda" else ["CPUExecutionProvider"]
    result = ort.InferenceSession(str(path), sess_options=options, providers=providers)
    if backend == "cuda" and "CUDAExecutionProvider" not in result.get_providers():
        raise RuntimeError("CUDA 初始化失败；没有改用 CPU。请检查驱动与 CUDA/cuDNN 依赖。")
    result.disable_fallback()
    return result


def composite(target, patch, matrix):
    # Conservative face-only alpha; not a semantic hair/occlusion mask.
    size = patch.shape[0]
    mask = np.zeros((size, size), np.float32)
    cv2.ellipse(mask, (size//2, round(size*.55)), (round(size*.25), round(size*.33)),
                0, 0, 360, 1, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), size*.028) * mask
    inv = cv2.invertAffineTransform(matrix)
    extent = target.shape[1::-1]
    alpha = cv2.warpAffine(mask, inv, extent)
    premul = cv2.warpAffine(patch.astype(np.float32)*mask[..., None], inv, extent)
    selected = alpha > 1e-6
    out = target.copy()
    out[selected] = np.rint(np.clip(target[selected]*(1-alpha[selected, None]) +
                                    premul[selected], 0, 255)).astype(np.uint8)
    return out


def prepare_swap(reference, models, backend="cuda", device=0, profile_dir=None):
    names = ("yunet_2023_mar.onnx", "arcface_w600k_r50.onnx", "hyperswap_1a_256.onnx")
    paths = [Path(models)/name for name in names]
    missing = [p.name for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError("缺少模型：" + ", ".join(missing))
    import onnxruntime as ort
    if backend == "cuda":
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("当前 ONNX Runtime 不提供 CUDA。Windows ARM 虚拟机请选择 CPU。")
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
    detector = session(ort, paths[0], "cpu", 0, None)
    src, _ = aligned(reference, points(detector, reference), ARC, 112)
    profiles = []
    def prefix(name):
        if profile_dir is None:
            return None
        p = Path(profile_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p/name
    encoder = session(ort, paths[1], backend, device, prefix("arcface"))
    try:
        identity = np.asarray(encoder.run(None, {encoder.get_inputs()[0].name: tensor(src)})[0],
                              dtype=np.float32).reshape(1, 512)
        norm = np.linalg.norm(identity)
        if not np.isfinite(norm) or norm < 1e-8:
            raise ValueError("ArcFace 返回无效特征")
        identity /= norm
    finally:
        if profile_dir is not None:
            profiles.append(encoder.end_profiling())
    del encoder  # avoid keeping two model sessions resident on 3 GB cards
    generator = session(ort, paths[2], backend, device, prefix("hyperswap"))
    inputs = generator.get_inputs()
    image_inputs = [i for i in inputs if len(i.shape) == 4]
    id_inputs = [i for i in inputs if len(i.shape) == 2]
    if len(inputs) != 2 or len(image_inputs) != 1 or len(id_inputs) != 1:
        raise ValueError("HyperSwap ONNX 的输入结构与本版本不兼容")

    def apply(target):
        dst, matrix = aligned(target, points(detector, target), SWAP, 256)
        output = generator.run(None, {image_inputs[0].name: tensor(dst),
                                      id_inputs[0].name: identity})[0]
        if output.shape != (1, 3, 256, 256) or not np.isfinite(output).all():
            raise ValueError(f"HyperSwap 输出无效：{output.shape}")
        patch = np.clip((output[0].transpose(1, 2, 0)[:, :, ::-1]+1)*127.5, 0, 255)
        return composite(target, patch, matrix)

    def finish():
        if profile_dir is not None:
            profiles.append(generator.end_profiling())
        return profiles
    return apply, finish


def swap(reference, target, models, backend="cuda", device=0, profile_dir=None):
    apply, finish = prepare_swap(reference, models, backend, device, profile_dir)
    try:
        output = apply(target)
    finally:
        profiles = finish()
    return output, profiles


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "target", "output", "models"):
        cli.add_argument("--"+name, required=True, type=Path)
    cli.add_argument("--backend", choices=["cuda","cpu"], default="cuda")
    cli.add_argument("--device-id", type=int, default=0)
    cli.add_argument("--profile-dir", type=Path)
    args = cli.parse_args()
    try:
        result, profiles = swap(read(args.reference), read(args.target), args.models,
                                args.backend, args.device_id, args.profile_dir)
        save(args.output, result)
        print(f"{result.shape[1]}x{result.shape[0]} → {args.output}")
        for profile in profiles:
            print("ORT profile:", profile)
    except Exception as exc:
        cli.exit(1, f"换脸失败：{exc}\n")


if __name__ == "__main__":
    main()
