"""Experimental local Windows head swap: FLUX.2 generation + v1.0.9-style masks."""
import argparse
import re
from pathlib import Path

import cv2
import numpy as np

from photo_swap import aligned, points, read, save, session, swap

FFHQ = np.array([[.37691676,.46864664],[.62285697,.46912813],[.50123859,.61331904],
                 [.39308822,.725411],[.61150205,.72490465]], np.float32)
HEAD_ANCHORS = ((FFHQ - np.array([.5,.60])) * 205 + np.array([256,175])) / 512
PROMPT = (
    "head_swap: Keep Picture 1 as the base. Transfer the exact whole head from Picture 2, "
    "including its hair, hairline, facial shape and features. Match the head position, size, "
    "pose and scene lighting of Picture 1. Join the jaw to the original neck. Restore only "
    "the background exposed by the old head. The gray areas in Picture 2 are only a mask guide. "
    "Do not copy any clothes, shoulders, or background from Picture 2. Keep the framing and body in Picture 1 fixed."
)


def semantic_head(image, detector, parser):
    anchors = points(detector, image)
    crop, matrix = aligned(image, anchors, HEAD_ANCHORS, 512)
    rgb = crop[:, :, ::-1].astype(np.float32) / 255.
    x = (rgb - np.array([.485,.456,.406], np.float32)) / np.array([.229,.224,.225], np.float32)
    logits, = parser.run(["output"], {parser.get_inputs()[0].name: np.ascontiguousarray(x.transpose(2,0,1)[None])})
    if logits.shape != (1, 19, 512, 512):
        raise ValueError(f"FaceParser 输出与 v1.0.9 不兼容：{logits.shape}")
    classes = logits[0].argmax(axis=0)
    selected = np.isin(classes, [*range(1,14),17,18]).astype(np.uint8)
    _, labels = cv2.connectedComponents(selected, connectivity=8)
    nose = np.rint(matrix @ np.append(anchors[2],1)).astype(int)
    nx, ny = nose
    if not (8 <= nx < 504 and 8 <= ny < 504):
        raise ValueError("头部遮罩的定位无效")
    region = labels[ny-8:ny+9,nx-8:nx+9]
    ys, xs = np.nonzero(region)
    if not len(xs):
        raise ValueError("没有找到与人脸相连的头部遮罩")
    nearest = np.argmin((xs-8)**2 + (ys-8)**2)
    component = region[ys[nearest], xs[nearest]]
    alpha = cv2.GaussianBlur((labels == component).astype(np.float32), (0,0), 1)
    return cv2.warpAffine(alpha, cv2.invertAffineTransform(matrix), image.shape[1::-1]), anchors


def merge_head(target, generated, old, new, face_width):
    """OpenCV equivalent of v1.0.9's separate replace/cleanup mattes."""
    h,w = target.shape[:2]
    if old.shape != (h,w) or new.shape != generated.shape[:2]:
        raise ValueError("图像与头部遮罩尺寸不一致")
    if not (0 < face_width <= w and np.isfinite(old).all() and np.isfinite(new).all()):
        raise ValueError("头部遮罩无效")
    dst = w,h
    generated = cv2.resize(generated,dst,interpolation=cv2.INTER_LINEAR)
    old = np.clip(old.astype(np.float32),0,1)
    new = np.clip(cv2.resize(new.astype(np.float32),dst),0,1)
    feather = float(np.clip(face_width*.012,1.5,5))
    cleanup = float(np.clip(face_width*.045,2,12))
    def kernel(radius):
        r=max(1,round(radius))
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
    def blur(mask,radius):
        return cv2.GaussianBlur(mask,(0,0),radius)
    replace = blur(cv2.erode(new,kernel(feather/2)),feather)*np.maximum(old,new)
    expanded = blur(cv2.dilate(old,kernel(cleanup)),cleanup*.28)
    removal = np.clip(1.5*(old*new + expanded*(1-new)),0,1)
    alpha = np.maximum(replace,removal)[...,None]
    return np.rint(np.clip(target*(1-alpha)+generated*alpha,0,255)).astype(np.uint8)


def generate(target, isolated, model, adapter, steps=4, edge=608):
    # Set offline mode before loading Hugging Face libraries.
    import os
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    from PIL import Image
    from diffusers import Flux2KleinPipeline

    def pil(image, size):
        return Image.fromarray(cv2.resize(image,size,interpolation=cv2.INTER_AREA)[:,:,::-1])

    h,w=target.shape[:2]
    scale=edge/max(h,w)
    w,h=(max(64,round(v*scale/16)*16) for v in (w,h))
    rh,rw=isolated.shape[:2]
    ratio=min(1,480/max(rw,rh))
    reference_size=(max(1,round(rw*ratio)),max(1,round(rh*ratio)))
    pipeline=Flux2KleinPipeline.from_pretrained(
        str(model), torch_dtype=torch.float32, local_files_only=True, use_safetensors=True
    ).to("cpu")
    pipeline.load_lora_weights(str(adapter.parent),weight_name=adapter.name,
                               adapter_name="head_swap",local_files_only=True)
    if "head_swap" not in pipeline.get_list_adapters().get("transformer", []):
        raise RuntimeError("换头适配器未加载到生成模型")
    pipeline.set_adapters(["head_swap"],adapter_weights=[1.0])
    with torch.inference_mode():
        output=pipeline(image=[pil(target,(w,h)),pil(isolated,reference_size)],
                        prompt=PROMPT,width=w,height=h,num_inference_steps=steps,
                        guidance_scale=1.0,generator=torch.Generator("cpu").manual_seed(42)).images[0]
    return np.ascontiguousarray(np.asarray(output.convert("RGB"))[:,:,::-1])


def generate_gguf(target, isolated, cli, weights, adapter, log, profile="baseline"):
    """Run the local, memory-mapped Windows CPU candidate with fixed v1.0.9 settings."""
    import subprocess
    from tempfile import TemporaryDirectory

    cli, weights, adapter, log = (Path(p).resolve() for p in (cli, weights, adapter, log))
    models = [weights/"flux-2-klein-4b-Q4_0.gguf", weights/"Qwen3-4B-Q4_K_M.gguf",
              weights/"flux2-vae.safetensors"]
    for item in [cli, adapter, *models]:
        if not item.is_file():
            raise FileNotFoundError(item)
    if adapter.stem != "head-swap":
        raise ValueError("适配器文件必须命名为 head-swap.safetensors")
    h,w=target.shape[:2]
    edge, reference_edge, threads = {"baseline": (608, 480, 2), "compact": (448, 352, 4)}[profile]
    scale=edge/max(h,w)
    w,h=(max(64,round(v*scale/16)*16) for v in (w,h))
    rh,rw=isolated.shape[:2]
    ratio=min(1,reference_edge/max(rw,rh))
    with TemporaryDirectory(prefix="FaceFusionHead-") as tmp:
        tmp=Path(tmp)
        first,second,result=(tmp/n for n in ("target.png","source.png","result.png"))
        save(first,cv2.resize(target,(w,h),interpolation=cv2.INTER_AREA))
        save(second,cv2.resize(isolated,(max(1,round(rw*ratio)),max(1,round(rh*ratio))),
                             interpolation=cv2.INTER_AREA))
        cmd=[str(cli),"--diffusion-model",str(models[0]),"--llm",str(models[1]),"--vae",str(models[2]),
             "-r",str(first),"-r",str(second),"-p",PROMPT+" <lora:head-swap:1>",
             "--lora-model-dir",str(adapter.parent),"--lora-apply-mode","forward",
             "--backend","cpu","--params-backend","disk","--mmap","--disable-prefetch",
             "--max-ram","3","--threads",str(threads),"--vae-tiling","--sampling-method","euler",
             "--cfg-scale","1","--steps","4","--seed","42","-W",str(w),"-H",str(h),
             "-o",str(result),"-v"]
        with log.open("w",encoding="utf-8") as stream:
            subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=1200,cwd=tmp)
        if not result.is_file():
            raise RuntimeError(f"量化后端没有生成图片：{log}")
        text=log.read_bytes().decode("utf-8",errors="replace").lower()
        applied = [(int(a),int(b)) for a,b in re.findall(
            r"\(\s*(\d+)\s*/\s*(\d+)\s*\)\s+lora tensors (?:have been|will be) applied",text)]
        if not any(a == b and b > 0 for a,b in applied) or any(msg in text for msg in
                  ("failed to load lora","failed to apply lora","no lora tensors","lora file not found")):
            raise RuntimeError(f"无法从日志确认换头适配器完整生效：{log}")
        return read(result)


def head_swap(reference,target,models,model,adapter, *, gguf_cli=None, log=None, profile="baseline"):
    models, model, adapter = map(Path,(models,model,adapter))
    files=[models/"yunet_2023_mar.onnx", models/"bisenet_resnet_34.onnx",
           models/"arcface_w600k_r50.onnx", models/"hyperswap_1a_256.onnx",adapter]
    if gguf_cli is None:
        files.append(model/"model_index.json")
    elif log is None:
        raise ValueError("量化后端需要日志路径")
    missing=[str(p) for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError("缺少本地换头权重或配置：" + ", ".join(missing))
    import onnxruntime as ort
    detector=session(ort,files[0],"cpu",0,None)
    parser=session(ort,files[1],"cpu",0,None)
    reference_head,_=semantic_head(reference,detector,parser)
    old,anchors=semantic_head(target,detector,parser)
    isolated=np.rint(reference*reference_head[...,None]+125*(1-reference_head[...,None])).astype(np.uint8)
    del detector,parser
    generated=(generate(target,isolated,model,adapter) if gguf_cli is None else
               generate_gguf(target,isolated,gguf_cli,model,adapter,log,profile))
    detector=session(ort,files[0],"cpu",0,None)
    parser=session(ort,files[1],"cpu",0,None)
    return finish_head_swap(reference, target, generated, models, detector, parser, old, anchors)


def finish_head_swap(reference, target, generated, models, detector, parser, old=None, anchors=None):
    if old is None:
        old,anchors=semantic_head(target,detector,parser)
    new,_=semantic_head(generated,detector,parser)
    # Convert inter-eye scale to an approximate face width; same rule for all photos.
    width=min(target.shape[1], float(np.linalg.norm(anchors[0]-anchors[1])*2.15))
    composited=merge_head(target,generated,old,new,width)
    refined,_=swap(reference,composited,models,backend="cpu")
    return refined


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("reference","target","output","models","flux-model","adapter"):
        cli.add_argument("--"+name,required=True,type=Path)
    cli.add_argument("--gguf-cli",type=Path)
    cli.add_argument("--generation-log",type=Path)
    cli.add_argument("--cpu-profile",choices=("baseline","compact"),default="baseline")
    a=cli.parse_args()
    try:
        save(a.output,head_swap(read(a.reference),read(a.target),a.models,a.flux_model,a.adapter,
                                gguf_cli=a.gguf_cli,log=a.generation_log,profile=a.cpu_profile))
    except Exception as exc:
        cli.exit(1,f"换头失败：{exc}\n")


if __name__=="__main__":
    main()
