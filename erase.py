#!/usr/bin/env python3
"""极简字幕擦除 CLI。

用法:
    uv run python erase.py <输入视频路径>

固定字幕区域为 (ymin=370, ymax=700, xmin=534, xmax=1388)，只使用 STTN-AUTO
对固定区域进行擦除，不进行字幕检测，不提供其他模式/参数。
输出文件默认保存为输入视频同目录下的 `<原名>_no_sub.mp4`。
"""

import argparse
import ctypes
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# 固定字幕区域（ymin, ymax, xmin, xmax）
SUBTITLE_AREA = (370, 700, 534, 1388)
MASK_PADDING = 10
MODEL_INPUT_WIDTH, MODEL_INPUT_HEIGHT = 640, 120
NEIGHBOR_STRIDE, REFERENCE_LENGTH = 5, 10
CHUNK_SIZE = 50

SCRIPT_DIR = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# STTN 模型结构（与原项目 backend/inpaint/sttn/auto_sttn.py 保持一致）
# ---------------------------------------------------------------------------

class InpaintGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        channel = 256
        stack_num = 8
        patchsize = [(80, 15), (32, 6), (10, 5), (5, 3)]
        self.transformer = nn.Sequential(
            *[TransformerBlock(patchsize, hidden=channel) for _ in range(stack_num)]
        )

        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, channel, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.decoder = nn.Sequential(
            deconv(channel, 128, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 64, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            deconv(64, 64, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 3, kernel_size=3, stride=1, padding=1),
        )

    def forward(self, masked_frames):
        b, t, c, h, w = masked_frames.size()
        enc_feat = self.encoder(masked_frames.view(b * t, c, h, w))
        _, c, h, w = enc_feat.size()
        enc_feat = self.transformer({"x": enc_feat, "b": b, "c": c})["x"]
        output = self.decoder(enc_feat)
        return torch.tanh(output)

    def infer(self, feat):
        t, c, _, _ = feat.size()
        return self.transformer({"x": feat, "b": 1, "c": c})["x"]


class deconv(nn.Module):
    def __init__(self, input_channel, output_channel, kernel_size=3, padding=0):
        super().__init__()
        self.conv = nn.Conv2d(input_channel, output_channel,
                              kernel_size=kernel_size, stride=1, padding=padding)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=True)
        return self.conv(x)


class Attention(nn.Module):
    def forward(self, query, key, value):
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(query.size(-1))
        p_attn = F.softmax(scores, dim=-1)
        p_val = torch.matmul(p_attn, value)
        return p_val, p_attn


class MultiHeadedAttention(nn.Module):
    def __init__(self, patchsize, d_model):
        super().__init__()
        self.patchsize = patchsize
        self.query_embedding = nn.Conv2d(d_model, d_model, kernel_size=1, padding=0)
        self.value_embedding = nn.Conv2d(d_model, d_model, kernel_size=1, padding=0)
        self.key_embedding = nn.Conv2d(d_model, d_model, kernel_size=1, padding=0)
        self.output_linear = nn.Sequential(
            nn.Conv2d(d_model, d_model, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.attention = Attention()

    def forward(self, x, b, c):
        bt, _, h, w = x.size()
        t = bt // b
        d_k = c // len(self.patchsize)
        output = []
        _query = self.query_embedding(x)
        _key = self.key_embedding(x)
        _value = self.value_embedding(x)
        for (width, height), query, key, value in zip(
            self.patchsize,
            torch.chunk(_query, len(self.patchsize), dim=1),
            torch.chunk(_key, len(self.patchsize), dim=1),
            torch.chunk(_value, len(self.patchsize), dim=1),
        ):
            out_w, out_h = w // width, h // height
            query = query.view(b, t, d_k, out_h, height, out_w, width)
            query = query.permute(0, 1, 3, 5, 2, 4, 6).contiguous().view(
                b, t * out_h * out_w, d_k * height * width)
            key = key.view(b, t, d_k, out_h, height, out_w, width)
            key = key.permute(0, 1, 3, 5, 2, 4, 6).contiguous().view(
                b, t * out_h * out_w, d_k * height * width)
            value = value.view(b, t, d_k, out_h, height, out_w, width)
            value = value.permute(0, 1, 3, 5, 2, 4, 6).contiguous().view(
                b, t * out_h * out_w, d_k * height * width)
            y, _ = self.attention(query, key, value)
            y = y.view(b, t, out_h, out_w, d_k, height, width)
            y = y.permute(0, 1, 4, 2, 5, 3, 6).contiguous().view(bt, d_k, h, w)
            output.append(y)
        output = torch.cat(output, 1)
        return self.output_linear(output)


class FeedForward(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(d_model, d_model, kernel_size=3, padding=2, dilation=2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(d_model, d_model, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class TransformerBlock(nn.Module):
    def __init__(self, patchsize, hidden=128):
        super().__init__()
        self.attention = MultiHeadedAttention(patchsize, d_model=hidden)
        self.feed_forward = FeedForward(hidden)

    def forward(self, x):
        x, b, c = x["x"], x["b"], x["c"]
        x = x + self.attention(x, b, c)
        x = x + self.feed_forward(x)
        return {"x": x, "b": b, "c": c}


# ---------------------------------------------------------------------------
# 推理与视频处理
# ---------------------------------------------------------------------------

class STTNInpaint:
    def __init__(self, device, model_path):
        self.device = device
        self.model = InpaintGenerator().to(self.device)
        state = torch.load(str(model_path), map_location="cpu", weights_only=True)
        self.model.load_state_dict(state["netG"])
        self.model.eval()
        self.neighbor_stride = NEIGHBOR_STRIDE
        self.ref_length = REFERENCE_LENGTH

    @staticmethod
    def _to_tensors(frames):
        frames_rgb = np.stack(
            [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames], axis=0
        )
        return torch.from_numpy(frames_rgb).permute(0, 3, 1, 2).contiguous().float().div(255)

    def get_ref_index(self, neighbor_ids, length):
        ref_index = []
        for i in range(0, length, self.ref_length):
            if i not in neighbor_ids:
                ref_index.append(i)
        return ref_index

    def inpaint(self, frames):
        frame_length = len(frames)
        feats = self._to_tensors(frames).unsqueeze(0) * 2 - 1
        feats = feats.to(self.device)
        comp_frames = [None] * frame_length
        with torch.no_grad():
            feats = self.model.encoder(
                feats.view(frame_length, 3, MODEL_INPUT_HEIGHT, MODEL_INPUT_WIDTH)
            )
            _, c, feat_h, feat_w = feats.size()
            feats = feats.view(1, frame_length, c, feat_h, feat_w)
            for f in range(0, frame_length, self.neighbor_stride):
                neighbor_ids = [
                    i for i in range(
                        max(0, f - self.neighbor_stride),
                        min(frame_length, f + self.neighbor_stride + 1),
                    )
                ]
                ref_ids = self.get_ref_index(neighbor_ids, frame_length)
                pred_feat = self.model.infer(feats[0, neighbor_ids + ref_ids, :, :, :])
                pred_img = torch.tanh(self.model.decoder(pred_feat[:len(neighbor_ids), :, :, :]))
                pred_img = (pred_img + 1) / 2
                pred_img = pred_img.cpu().permute(0, 2, 3, 1).numpy() * 255
                for i in range(len(neighbor_ids)):
                    idx = neighbor_ids[i]
                    img = pred_img[i].astype(np.uint8)
                    if comp_frames[idx] is None:
                        comp_frames[idx] = img
                    else:
                        comp_frames[idx] = (
                            comp_frames[idx].astype(np.float32) * 0.5
                            + img.astype(np.float32) * 0.5
                        )
        return comp_frames


class FFmpegWriter:
    def __init__(self, output_path, fps, size, ffmpeg):
        w, h = size
        cmd = [
            ffmpeg, "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{w}x{h}", "-pix_fmt", "bgr24", "-r", str(fps), "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
            "-loglevel", "error", str(output_path),
        ]
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )

    def write(self, frame):
        try:
            self.proc.stdin.write(frame.tobytes())
        except BrokenPipeError:
            pass

    def release(self):
        try:
            self.proc.stdin.close()
        except BrokenPipeError:
            pass
        self.proc.wait()


def find_model_path() -> Path:
    candidates = [
        SCRIPT_DIR / "infer_model.pth",
        SCRIPT_DIR / "models" / "infer_model.pth",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError("未找到模型文件 infer_model.pth（应位于脚本同目录）")


def select_device():
    try:
        import torch_directml
        if torch_directml.is_available() and torch_directml.device_count() > 0:
            idx = torch_directml.default_device()
            return (
                torch_directml.device(idx),
                f"DirectML ({torch_directml.device_name(idx)})",
            )
    except Exception:
        pass
    if torch.cuda.is_available():
        return torch.device("cuda:0"), f"CUDA ({torch.cuda.get_device_name(0)})"
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps"), "MPS"
    return torch.device("cpu"), "CPU"


def readable_path(path) -> str:
    if sys.platform != "win32":
        return str(path)
    buf = ctypes.create_unicode_buffer(4096)
    ctypes.windll.kernel32.GetShortPathNameW(str(path), buf, 4096)
    return buf.value or str(path)


def build_mask(height: int, width: int) -> np.ndarray:
    ymin, ymax, xmin, xmax = SUBTITLE_AREA
    mask = np.zeros((height, width), dtype=np.uint8)
    x1 = max(0, xmin - MASK_PADDING)
    y1 = max(0, ymin - MASK_PADDING)
    x2 = xmax + MASK_PADDING
    y2 = ymax + MASK_PADDING
    cv2.rectangle(mask, (x1, y1), (x2, y2), 255, thickness=-1)
    _, mask = cv2.threshold(mask, 127, 1, cv2.THRESH_BINARY)
    return mask


def compute_inpaint_area(width: int, height: int, split_h: int, mask: np.ndarray):
    """固定区域 mask 只有一个矩形孤岛，等价于原项目 get_inpaint_area_by_mask 的结果。"""
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return []
    min_y, max_y = int(ys.min()), int(ys.max()) + 1
    center_y = int(ys.mean())
    half_h = split_h // 2
    ymin = max(0, center_y - half_h)
    ymax = ymin + split_h
    if ymax > height:
        ymax = height
        ymin = max(0, height - split_h)
    if ymin > min_y or ymax < max_y:
        if max_y - min_y <= split_h:
            ymin = min_y
            ymax = ymin + split_h
            if ymax > height:
                ymax = height
                ymin = max(0, height - split_h)
        else:
            island_center = (min_y + max_y) // 2
            ymin = max(0, island_center - half_h)
            ymax = ymin + split_h
            if ymax > height:
                ymax = height
                ymin = max(0, height - split_h)
    return [(int(ymin), int(ymax), 0, width)]


def main() -> int:
    parser = argparse.ArgumentParser(description="极简字幕擦除 CLI（固定区域，仅 STTN-AUTO）")
    parser.add_argument("video", help="输入视频路径")
    args = parser.parse_args()

    input_path = Path(args.video)
    if not input_path.is_file():
        print(f"错误: 输入视频不存在: {args.video}", file=sys.stderr)
        return 1
    output_path = input_path.with_name(f"{input_path.stem}_no_sub.mp4")

    model_path = find_model_path()
    device, device_name = select_device()

    print(f"输入视频: {input_path}")
    print(f"输出视频: {output_path}")
    print(f"固定字幕区域 (ymin,ymax,xmin,xmax): {SUBTITLE_AREA}")
    print(f"模型: {model_path}")
    print(f"设备: {device_name}")
    print("正在加载模型...", flush=True)

    t0 = time.perf_counter()
    sttn = STTNInpaint(device, model_path)
    print(f"模型加载完成: {time.perf_counter() - t0:.2f} s", flush=True)

    cap = cv2.VideoCapture(readable_path(input_path))
    if not cap.isOpened():
        print(f"错误: 无法打开视频: {input_path}", file=sys.stderr)
        return 1
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) + 0.5)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) + 0.5)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) + 0.5)

    mask = build_mask(height, width)
    split_h = int(width * 3 / 16)
    inpaint_area = compute_inpaint_area(width, height, split_h, mask)
    if not inpaint_area:
        print("错误: 固定字幕区域不在视频画面内", file=sys.stderr)
        return 1
    print(f"视频信息: {width}x{height}, {fps:.2f} fps, {frame_count} 帧")
    print(f"擦除区域 (ymin,ymax,xmin,xmax): {inpaint_area}", flush=True)

    if output_path.exists():
        output_path.unlink()

    ffmpeg = shutil.which("ffmpeg")
    temp_video_path = None
    if ffmpeg:
        tmp = tempfile.NamedTemporaryFile(
            suffix=".mp4", dir=str(output_path.parent), delete=False
        )
        tmp.close()
        temp_video_path = Path(tmp.name)
        writer = FFmpegWriter(temp_video_path, fps, (width, height), ffmpeg)
    else:
        print("未找到系统 ffmpeg，使用 OpenCV 编码（无音频）")
        writer = cv2.VideoWriter(
            readable_path(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )

    processed = 0
    try:
        while True:
            frames = []
            for _ in range(CHUNK_SIZE):
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(frame)
            if not frames:
                break

            comps = {}
            for k, (ay0, ay1, _, _) in enumerate(inpaint_area):
                scaled = [
                    cv2.resize(frame[ay0:ay1, :, :], (MODEL_INPUT_WIDTH, MODEL_INPUT_HEIGHT))
                    for frame in frames
                ]
                comps[k] = sttn.inpaint(scaled)

            for j, frame in enumerate(frames):
                for k, (ay0, ay1, _, _) in enumerate(inpaint_area):
                    comp = cv2.resize(comps[k][j], (width, split_h))
                    comp = cv2.cvtColor(comp.astype(np.uint8), cv2.COLOR_BGR2RGB)
                    mask_area = mask[ay0:ay1, :, None]
                    frame[ay0:ay1, :, :] = (
                        mask_area * comp + (1 - mask_area) * frame[ay0:ay1, :, :]
                    )
                writer.write(frame)

            processed += len(frames)
            print(f"处理进度: {processed}/{frame_count} 帧", flush=True)
    finally:
        cap.release()
        writer.release()

    if ffmpeg and temp_video_path is not None:
        try:
            cmd = [
                ffmpeg, "-y",
                "-i", str(temp_video_path),
                "-i", str(input_path),
                "-map", "0:v:0", "-map", "1:a:0?",
                "-c", "copy", "-loglevel", "error",
                str(output_path),
            ]
            subprocess.run(cmd, check=True)
        except Exception as exc:
            print(f"音频合并失败，仅保存视频: {exc}")
            shutil.move(str(temp_video_path), str(output_path))
        finally:
            if temp_video_path.exists():
                temp_video_path.unlink()

    elapsed = time.perf_counter() - t0
    print(f"完成: {output_path} ({output_path.stat().st_size / 1024 / 1024:.2f} MB)")
    print(f"总耗时: {elapsed:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
