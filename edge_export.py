#!/usr/bin/env python3
"""
Jetson Orin Edge Deployment Script for First Hour UAV Perception.

Standalone embedded-GPU module documenting and running:
  1. YOLO object detector export to ONNX and TensorRT FP16 engine (`--format engine`)
  2. Multi-object ByteTrack persistent ID tracking across skipped frames
  3. Frame-skipping inference scheduler (`--frame-skip N`) for 30+ FPS real-time UAV feeds
     on NVIDIA Jetson Orin Nano / AGX Orin (JetPack 6.x) without bloating the command server.

Usage examples (on Jetson Orin):
  python edge_export.py --weights yolov8n_disaster.pt --format onnx --imgsz 640
  python edge_export.py --weights yolov8n_disaster.pt --format engine --fp16 --frame-skip 3
  python edge_export.py --dry-run --frame-skip 3
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class EdgeExportConfig:
    """Configuration for Jetson Orin TensorRT FP16 + ByteTrack + frame-skipping pipeline."""

    weights_path: str = "yolov8n_disaster.pt"
    export_format: str = "engine"  # "onnx" or "engine"
    imgsz: int = 640
    half_fp16: bool = True
    workspace_gb: int = 4
    frame_skip: int = 3  # Run TensorRT YOLO every 3rd frame; interpolate ByteTrack state in between
    conf_threshold: float = 0.25
    iou_threshold: float = 0.45
    tracker_config: str = "bytetrack.yaml"
    jetson_power_mode: str = "MAXN"


def export_yolo_to_onnx(config: EdgeExportConfig) -> Path:
    """Export PyTorch YOLO weights to static/dynamic ONNX for TensorRT ingestion."""
    try:
        from ultralytics import YOLO  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Ultralytics/PyTorch is only required on the export host/Jetson, not the First Hour backend. "
            "Run with --dry-run to inspect the pipeline or install ultralytics on Jetson Orin."
        ) from exc

    weights = Path(config.weights_path)
    if not weights.is_file():
        raise FileNotFoundError(f"YOLO weights file not found: {weights}")

    model = YOLO(str(weights))
    onnx_out = model.export(
        format="onnx",
        imgsz=config.imgsz,
        half=False,  # Keep ONNX FP32 so TensorRT trtexec builds clean FP16 calibration
        simplify=True,
        opset=17,
        dynamic=False,
    )
    return Path(str(onnx_out))


def build_tensorrt_fp16_engine(onnx_path: Path, config: EdgeExportConfig) -> Path:
    """Compile ONNX model into a Jetson Orin TensorRT FP16 .engine via trtexec."""
    engine_path = onnx_path.with_suffix(".engine")
    trtexec_cmd = [
        "/usr/src/tensorrt/bin/trtexec",
        f"--onnx={onnx_path}",
        f"--saveEngine={engine_path}",
        f"--memPoolSize=workspace:{config.workspace_gb * 1024}",
        "--minShapes=images:1x3x640x640",
        "--optShapes=images:1x3x640x640",
        "--maxShapes=images:1x3x640x640",
    ]
    if config.half_fp16:
        trtexec_cmd.append("--fp16")

    result = subprocess.run(trtexec_cmd, check=False, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"trtexec FP16 build failed ({result.returncode}): {result.stderr[-400:]}")
    return engine_path


class EdgeByteTrackStream:
    """
    Frame-skipping UAV inference loop with ByteTrack persistent ID prediction.

    Runs heavy TensorRT FP16 inference only on keyframes (frame_idx % frame_skip == 0),
    and projects persistent ByteTrack bounding boxes forward by estimated pixel velocity
    on intermediate frames to stay within Jetson Orin thermal & latency budgets.
    """

    def __init__(self, frame_skip: int = 3, conf_threshold: float = 0.25) -> None:
        self.frame_skip = max(1, frame_skip)
        self.conf_threshold = conf_threshold
        self._active_tracks: Dict[str, Dict[str, Any]] = {}

    def step_frame(
        self,
        frame_index: int,
        raw_detections: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """
        Process one video frame.

        Returns ("KEYFRAME_TRT_FP16" | "SKIPPED_BYTETRACK_PRED", active_tracks).
        """
        if frame_index % self.frame_skip == 0:
            updated: Dict[str, Dict[str, Any]] = {}
            for det in raw_detections or []:
                tid = str(det["track_id"])
                bbox = [float(v) for v in det["bbox"]]
                prev = self._active_tracks.get(tid)
                if prev is not None:
                    vx = ((bbox[0] + bbox[2]) - (prev["bbox"][0] + prev["bbox"][2])) * 0.5 / self.frame_skip
                    vy = ((bbox[1] + bbox[3]) - (prev["bbox"][1] + prev["bbox"][3])) * 0.5 / self.frame_skip
                else:
                    vx, vy = 0.0, 0.0
                updated[tid] = {
                    "track_id": tid,
                    "object_class": det["object_class"],
                    "confidence": float(det["confidence"]),
                    "bbox": [int(round(v)) for v in bbox],
                    "velocity": [vx, vy],
                }
            self._active_tracks = updated
            return "KEYFRAME_TRT_FP16", list(self._active_tracks.values())

        # Skipped frame: propagate active ByteTrack boxes linearly without GPU inference
        predicted: List[Dict[str, Any]] = []
        for trk in self._active_tracks.values():
            vx, vy = trk["velocity"]
            x1, y1, x2, y2 = trk["bbox"]
            new_bbox = [int(round(x1 + vx)), int(round(y1 + vy)), int(round(x2 + vx)), int(round(y2 + vy))]
            trk["bbox"] = new_bbox
            predicted.append(
                {
                    "track_id": trk["track_id"],
                    "object_class": trk["object_class"],
                    "confidence": trk["confidence"],
                    "bbox": new_bbox,
                    "propagated": True,
                }
            )
        return "SKIPPED_BYTETRACK_PRED", predicted


def run_jetson_stream_simulation(frame_skip: int = 3) -> Dict[str, Any]:
    """Verify frame-skipping + ByteTrack track persistence on synthetic UAV frames."""
    stream = EdgeByteTrackStream(frame_skip=frame_skip)
    summary = []
    t0 = time.perf_counter()
    for idx in range(9):
        if idx % frame_skip == 0:
            sample = [
                {
                    "track_id": "TRK-101",
                    "object_class": "stranded_school_civilians",
                    "confidence": 0.91,
                    "bbox": [180 + idx * 4, 120 + idx * 2, 248 + idx * 4, 174 + idx * 2],
                },
                {
                    "track_id": "TRK-105",
                    "object_class": "water_glare_anomaly",
                    "confidence": 0.44,
                    "bbox": [410 + idx * 2, 210, 470 + idx * 2, 260],
                },
            ]
            mode, tracks = stream.step_frame(idx, sample)
        else:
            mode, tracks = stream.step_frame(idx)
        summary.append({"frame": idx, "mode": mode, "track_count": len(tracks)})
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "frame_skip": frame_skip,
        "effective_gpu_duty_cycle_pct": round(100.0 / frame_skip, 1),
        "elapsed_ms": elapsed_ms,
        "frames": summary,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Jetson Orin YOLO + ByteTrack + TensorRT FP16 Edge Export")
    parser.add_argument("--weights", default="yolov8n_disaster.pt", help="Path to trained YOLO .pt weights")
    parser.add_argument("--format", choices=["onnx", "engine"], default="engine", help="Target edge export artifact")
    parser.add_argument("--imgsz", type=int, default=640, help="Square network input resolution")
    parser.add_argument("--frame-skip", type=int, default=3, help="Process every Nth frame via TRT; ByteTrack predicts rest")
    parser.add_argument("--workspace-gb", type=int, default=4, help="TensorRT builder workspace in GB")
    parser.add_argument("--fp16", action="store_true", default=True, help="Enable TensorRT FP16 precision")
    parser.add_argument("--dry-run", action="store_true", help="Print deployment plan and simulate ByteTrack frame-skipping")
    args = parser.parse_args(argv)

    cfg = EdgeExportConfig(
        weights_path=args.weights,
        export_format=args.format,
        imgsz=args.imgsz,
        half_fp16=args.fp16,
        workspace_gb=args.workspace_gb,
        frame_skip=args.frame_skip,
    )

    if args.dry_run:
        plan = {
            "target_device": "NVIDIA Jetson Orin (JetPack 6 / TensorRT FP16)",
            "config": asdict(cfg),
            "trtexec_command": (
                f"/usr/src/tensorrt/bin/trtexec --onnx=yolov8n_disaster.onnx "
                f"--saveEngine=yolov8n_disaster_fp16.engine --fp16 --memPoolSize=workspace:{cfg.workspace_gb * 1024}"
            ),
            "bytetrack_simulation": run_jetson_stream_simulation(cfg.frame_skip),
        }
        print(json.dumps(plan, indent=2))
        return 0

    onnx_path = export_yolo_to_onnx(cfg)
    print(f"Exported ONNX artifact: {onnx_path}")
    if cfg.export_format == "engine":
        engine_path = build_tensorrt_fp16_engine(onnx_path, cfg)
        print(f"Built TensorRT FP16 engine: {engine_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
