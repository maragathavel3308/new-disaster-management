"""First Hour 8-agent disaster assessment pipeline, Sentinel ML classifier, and offline scenarios."""

from __future__ import annotations

import base64
import io
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, TypedDict

import httpx
import numpy as np
from PIL import Image, ImageDraw

from backend.geo_engine import (
    ChennaiRoadNetwork,
    METERS_PER_DEG_LAT,
    build_chennai_road_network,
    build_default_chennai_gcps,
    evaluate_georef_scorecard,
    georeference_pixel,
    project_ground_to_pixel,
)
from backend.models import (
    AgentDebateEntry,
    CaseFile,
    ChallengeItem,
    CommanderDecisionRequest,
    DetectionRecord,
    DisasterClass,
    DispatchAssignment,
    GNSSTelemetry,
    GeorefScorecard,
    RoadEdge,
    RoutePlan,
    ScenarioName,
    SurveillanceZone,
    SystemStateResponse,
    TimeStepSnapshot,
    TriageCell,
)

CONFIDENCE_CHALLENGE_THRESHOLD = 0.55
TIMESTEP_LABELS = ["Before", "T+15m", "T+30m", "T+60m"]
TIMESTEP_MINUTES = {"Before": 0, "T+15m": 15, "T+30m": 30, "T+60m": 60}


class PipelineState(TypedDict):
    """Shared typed state passed sequentially across all 8 First Hour agents."""

    scenario_id: ScenarioName
    disaster_type: DisasterClass
    timestep: str
    elapsed_minutes: int
    telemetry: GNSSTelemetry
    road_network: ChennaiRoadNetwork
    raw_observations: List[Dict[str, Any]]
    zone_configs: List[Dict[str, Any]]
    baseline_route_edges: Dict[str, List[str]]
    surveillance_zones: List[SurveillanceZone]
    scout_tracks: List[Dict[str, Any]]
    detections: List[DetectionRecord]
    georef_scorecard: Optional[GeorefScorecard]
    sar_scores_by_zone: Dict[str, int]
    routes: List[RoutePlan]
    triage_ranking: List[TriageCell]
    dispatches: List[DispatchAssignment]
    challenges: List[ChallengeItem]
    decision_overrides: Dict[str, Dict[str, Any]]
    debate_feed: List[AgentDebateEntry]
    case_files: List[CaseFile]
    zone_reasoning: Dict[str, List[Dict[str, str]]]
    annotated_frame_b64: str


# ---------------------------------------------------------------------------
# Environment / Optional Gemini API Helper (No extra dependencies required)
# ---------------------------------------------------------------------------

def _read_gemini_config(allow_during_pytest: bool = False) -> Tuple[Optional[str], str]:
    """Read optional GEMINI_API_KEY and GEMINI_MODEL from env or local .env file."""
    model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
    if not allow_during_pytest and (os.environ.get("PYTEST_CURRENT_TEST") or "pytest" in sys.modules):
        return None, model

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if not api_key and env_path.is_file():
        try:
            for raw_line in env_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k == "GEMINI_API_KEY" and v:
                    api_key = v
                elif k == "GEMINI_MODEL" and v:
                    model = v
        except OSError:
            pass
    if not api_key or api_key.lower().startswith("your_") or "example" in api_key.lower():
        return None, model
    return api_key, model


def _try_gemini_vision_classification(
    image_bytes: bytes,
    mime_type: str,
    http_client: Optional[httpx.Client] = None,
    api_key_override: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Optional Gemini REST API vision enhancement; returns None cleanly on offline/errors."""
    api_key, model = _read_gemini_config(allow_during_pytest=bool(api_key_override))
    if api_key_override:
        api_key = api_key_override
    if not api_key:
        return None
    endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    prompt = (
        "Classify this aerial/ground disaster assessment image into exactly one of: "
        "flood, earthquake, cyclone, landslide, wildfire, normal. "
        "Reply as strict JSON with keys: disaster_type, confidence (0..1), summary."
    )
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {
                        "inline_data": {
                            "mime_type": mime_type,
                            "data": base64.b64encode(image_bytes).decode("ascii"),
                        }
                    },
                ]
            }
        ],
        "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
    }
    try:
        if http_client is not None:
            resp = http_client.post(endpoint, params={"key": api_key}, json=payload)
        else:
            with httpx.Client(timeout=4.5) as client:
                resp = client.post(endpoint, params={"key": api_key}, json=payload)
        if resp.status_code != 200:
            return None
        data = resp.json()
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        parsed = json.loads(text)
        label = str(parsed.get("disaster_type", "")).strip().lower()
        if label not in ("flood", "earthquake", "cyclone", "landslide", "wildfire", "normal"):
            return None
        conf = float(parsed.get("confidence", 0.78))
        conf = max(0.35, min(0.99, conf))
        summary = str(parsed.get("summary", "Gemini multimodal assessment"))[:180]
        return {
            "disaster_type": label,
            "confidence": round(conf, 2),
            "summary": summary,
            "source": "gemini_api",
        }
    except Exception:
        return None


def _try_gemini_text_explanation(
    system_instruction: str,
    structured_context: Dict[str, Any],
    max_chars: int = 320,
    http_client: Optional[httpx.Client] = None,
    api_key_override: Optional[str] = None,
) -> Optional[str]:
    """Optional Gemini REST API reasoning helper for Devil's Advocate & Commander Briefing."""
    api_key, model = _read_gemini_config(allow_during_pytest=bool(api_key_override))
    if api_key_override:
        api_key = api_key_override
    if not api_key:
        return None
    endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "systemInstruction": {"parts": [{"text": system_instruction}]},
        "contents": [{"parts": [{"text": json.dumps(structured_context, ensure_ascii=True)}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 180},
    }
    try:
        if http_client is not None:
            resp = http_client.post(endpoint, params={"key": api_key}, json=payload)
        else:
            with httpx.Client(timeout=3.5) as client:
                resp = client.post(endpoint, params={"key": api_key}, json=payload)
        if resp.status_code != 200:
            return None
        data = resp.json()
        text = str(data["candidates"][0]["content"]["parts"][0]["text"]).strip()
        cleaned = " ".join(text.replace("<", "").replace(">", "").split())
        return cleaned[:max_chars] if cleaned else None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Sentinel NumPy Hazard Scorer & Pillow/NumPy Visual Pattern Classifier
# ---------------------------------------------------------------------------

# Pre-calibrated NumPy logistic weights for Sentinel hazard scoring:
# [rainfall_surge_norm, low_elevation_risk, hist_hazard_idx, water_coast_prox, infra_exposure, instability_idx]
_SENTINEL_WEIGHTS = np.array([1.45, 1.05, 0.95, 1.15, 0.85, 1.10], dtype=np.float64)
_SENTINEL_BIAS = -3.15


def score_sentinel_zone_hazard(features: List[float]) -> Tuple[float, str, bool, int]:
    """Weighted NumPy logistic hazard model returning (score, tier, extra_surveillance, interval_min)."""
    x = np.asarray(features, dtype=np.float64)
    logit = float(np.dot(x, _SENTINEL_WEIGHTS) + _SENTINEL_BIAS)
    score = round(float(1.0 / (1.0 + math.exp(-logit))), 3)
    if score >= 0.68:
        return score, "High", True, 10
    if score >= 0.42:
        return score, "Medium", False, 30
    return score, "Low", False, 60


def classify_disaster_image(
    image_bytes: bytes,
    filename: str = "frame.jpg",
) -> Dict[str, Any]:
    """
    Classify uploaded image into flood/earthquake/cyclone/landslide/wildfire/normal
    using Pillow + pure NumPy visual pattern analysis (plus optional Gemini enhancement).
    """
    with Image.open(io.BytesIO(image_bytes)) as img_raw:
        rgb_img = img_raw.convert("RGB")
        orig_w, orig_h = rgb_img.size
        analysis_img = rgb_img.resize((256, 256), Image.Resampling.BILINEAR)
        arr = np.asarray(analysis_img, dtype=np.float32)

    r = arr[:, :, 0]
    g = arr[:, :, 1]
    b = arr[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    sat = (max_c - min_c) / np.maximum(max_c, 1.0)

    # Spatial gradients in pure NumPy (in-place absolute values minimize temp allocations)
    gx = np.zeros_like(lum)
    np.subtract(lum[:, 1:], lum[:, :-1], out=gx[:, 1:])
    np.abs(gx, out=gx)
    gy = np.zeros_like(lum)
    np.subtract(lum[1:, :], lum[:-1, :], out=gy[1:, :])
    np.abs(gy, out=gy)
    grad_mag = gx + gy

    inv_pixels = 1.0 / 65536.0
    gx_mean = float(gx.sum()) * inv_pixels
    gy_mean = float(gy.sum()) * inv_pixels
    mean_grad = gx_mean + gy_mean
    grad_anisotropy = abs(gx_mean - gy_mean) / max(1.0, mean_grad)

    # Semantic spectral masks
    fire_mask = (r > 155.0) & (r > g + 22.0) & (r > b + 55.0) & (g > 45.0) & (b < 115.0)
    water_blue_mask = (b > r + 14.0) & (b > g + 4.0) & (lum < 175.0)
    mud_water_mask = (
        (r > 65.0)
        & (r < 170.0)
        & (g > 55.0)
        & (g < 155.0)
        & (b > 35.0)
        & (b < 120.0)
        & (np.abs(r - g) < 22.0)
        & (grad_mag < 16.0)
    )
    flood_mask = water_blue_mask | mud_water_mask
    rubble_mask = (sat < 0.20) & (lum > 60.0) & (lum < 190.0) & (grad_mag > 22.0)
    cloud_storm_mask = (sat < 0.22) & ((lum > 175.0) | ((b > r + 5.0) & (lum > 105.0)))
    earth_slide_mask = (r > g + 12.0) & (g > b + 12.0) & (r > 95.0) & (r < 205.0) & (b < 110.0)
    veg_mask = (g > r + 10.0) & (g > b + 12.0) & (g > 55.0)

    # Fast C-level count_nonzero avoids casting bool masks to float64
    fire_frac = np.count_nonzero(fire_mask) * inv_pixels
    flood_frac = np.count_nonzero(flood_mask) * inv_pixels
    blue_frac = np.count_nonzero(water_blue_mask) * inv_pixels
    rubble_frac = np.count_nonzero(rubble_mask) * inv_pixels
    cloud_frac = np.count_nonzero(cloud_storm_mask) * inv_pixels
    slide_frac = np.count_nonzero(earth_slide_mask) * inv_pixels
    veg_frac = np.count_nonzero(veg_mask) * inv_pixels
    mean_sat = float(sat.sum()) * inv_pixels
    mean_lum = float(lum.sum()) * inv_pixels
    smooth_frac = np.count_nonzero(grad_mag < 12.0) * inv_pixels

    # Diagonal slope gradient asymmetry for landslides (top-left vs bottom-right contrast)
    inv_quad = 1.0 / (128.0 * 128.0)
    inv_half = 1.0 / (128.0 * 256.0)
    tl_brown = np.count_nonzero(earth_slide_mask[:128, :128]) * inv_quad
    br_brown = np.count_nonzero(earth_slide_mask[128:, 128:]) * inv_quad
    top_brown = np.count_nonzero(earth_slide_mask[:128, :]) * inv_half
    bot_brown = np.count_nonzero(earth_slide_mask[128:, :]) * inv_half
    diag_asym = abs(tl_brown - br_brown) + 0.5 * abs(top_brown - bot_brown)

    logits = {
        "wildfire": 4.8 * fire_frac + 1.8 * (float((r - b).sum()) * inv_pixels / 255.0) - 0.6 * blue_frac - 0.4,
        "flood": 3.4 * blue_frac + 2.6 * flood_frac + 0.9 * smooth_frac - 0.9 * rubble_frac - 0.8 * fire_frac - 0.35,
        "earthquake": 3.8 * rubble_frac + 1.6 * min(1.0, mean_grad / 45.0) + 0.9 * (1.0 - min(1.0, mean_sat * 2.5)) - 0.9 * blue_frac - 0.45,
        "cyclone": 2.9 * cloud_frac + 1.8 * grad_anisotropy + 0.8 * float(mean_lum > 145.0 and mean_sat < 0.25) - 0.7 * fire_frac - 0.45,
        "landslide": 3.9 * slide_frac + 2.1 * diag_asym + 0.6 * veg_frac - 0.8 * blue_frac - 0.45,
        "normal": 2.8 * veg_frac + 1.2 * float(mean_grad < 28.0 and fire_frac < 0.03 and blue_frac < 0.22 and rubble_frac < 0.14) - 2.2 * fire_frac - 1.5 * rubble_frac - 2.0 * slide_frac - 0.3,
    }

    # Softmax calibration
    keys = list(logits.keys())
    raw_vals = np.array([logits[k] * 2.4 for k in keys], dtype=np.float64)
    exp_vals = np.exp(raw_vals - np.max(raw_vals))
    probs = exp_vals / np.sum(exp_vals)
    prob_map = {k: round(float(p), 3) for k, p in zip(keys, probs)}

    best_idx = int(np.argmax(probs))
    predicted_class: DisasterClass = keys[best_idx]  # type: ignore[assignment]
    confidence = round(float(max(0.42, min(0.97, probs[best_idx] + 0.18))), 2)
    classifier_source = "offline_numpy_pillow"
    summary_cues = {
        "wildfire": "Thermal flame chroma & dark smoke plume gradient detected.",
        "flood": "Broad low-gradient inundation sheet / turbid water reflectance detected.",
        "earthquake": "Dense high-frequency structural rubble edges & desaturated dust texture.",
        "cyclone": "High-albedo storm cloud band with directional wind-shear streaks.",
        "landslide": "Asymmetric ochre/mud scar cutting across vegetated slope.",
        "normal": "Balanced foliage/urban structure with no acute disaster spectral anomaly.",
    }[predicted_class]

    # Optional Gemini enhancement when GEMINI_API_KEY is configured
    mime = "image/png" if filename.lower().endswith(".png") else "image/jpeg"
    gemini_result = _try_gemini_vision_classification(image_bytes, mime)
    if gemini_result is not None:
        predicted_class = gemini_result["disaster_type"]  # type: ignore[assignment]
        confidence = gemini_result["confidence"]
        summary_cues = gemini_result["summary"]
        classifier_source = "gemini_api"

    # Extract saliency bounding boxes from 4x4 grid over anomaly energy
    saliency = np.zeros_like(lum)
    if predicted_class == "wildfire":
        saliency = fire_mask.astype(np.float32) * 2.0 + grad_mag / 80.0
    elif predicted_class == "flood":
        saliency = flood_mask.astype(np.float32) * 1.8 + (255.0 - lum) / 255.0 * 0.4
    elif predicted_class == "earthquake":
        saliency = rubble_mask.astype(np.float32) * 1.8 + grad_mag / 50.0
    elif predicted_class == "cyclone":
        saliency = cloud_storm_mask.astype(np.float32) * 1.6 + grad_mag / 70.0
    elif predicted_class == "landslide":
        saliency = earth_slide_mask.astype(np.float32) * 2.0 + grad_mag / 60.0
    else:
        saliency = grad_mag / 80.0

    # Vectorized 4x4 grid cell averages in a single NumPy reduction
    grid_means = saliency.reshape(4, 64, 4, 64).mean(axis=(1, 3))
    cell_scores: List[Tuple[float, int, int]] = [
        (float(grid_means[gy_idx, gx_idx]), gx_idx, gy_idx)
        for gy_idx in range(4)
        for gx_idx in range(4)
    ]
    cell_scores.sort(reverse=True)

    obj_labels = {
        "flood": ["inundated_roadway", "stranded_vehicle_cluster", "water_glare_anomaly"],
        "earthquake": ["collapsed_concrete_bay", "blocked_debris_lane", "tarpaulin_shadow_cluster"],
        "cyclone": ["storm_surge_breach", "downed_power_corridor", "sea_spray_glare"],
        "landslide": ["slope_failure_toe", "buried_road_segment", "canopy_shadow_anomaly"],
        "wildfire": ["active_flame_front", "dense_smoke_pocket", "thermal_reflection"],
        "normal": ["clear_urban_block", "passable_corridor", "low_contrast_rooftop"],
    }[predicted_class]

    extracted_boxes: List[Dict[str, Any]] = []
    scale_x = orig_w / 256.0
    scale_y = orig_h / 256.0
    for idx in range(3):
        score_val, gx_idx, gy_idx = cell_scores[idx]
        x1 = int(max(4, (gx_idx * 64 + 6) * scale_x))
        y1 = int(max(4, (gy_idx * 64 + 6) * scale_y))
        x2 = int(min(orig_w - 4, ((gx_idx + 1) * 64 - 6) * scale_x))
        y2 = int(min(orig_h - 4, ((gy_idx + 1) * 64 - 6) * scale_y))
        # Third box intentionally simulates an uncertain peripheral signature if overall confidence is moderate
        det_conf = round(max(0.41, min(0.95, confidence - idx * 0.14)), 2)
        if idx == 2 and predicted_class != "normal":
            det_conf = min(det_conf, 0.49)
        extracted_boxes.append(
            {
                "track_id": f"TRK-U{idx + 1:02d}",
                "object_class": obj_labels[idx],
                "bbox": [x1, y1, x2, y2],
                "confidence": det_conf,
                "saliency_score": round(score_val, 3),
                "sar_damage_score": 0 if predicted_class == "normal" else max(1, 4 - idx),
            }
        )

    return {
        "disaster_type": predicted_class,
        "confidence": confidence,
        "probabilities": prob_map,
        "summary": summary_cues,
        "classifier_source": classifier_source,
        "image_size": [orig_w, orig_h],
        "visual_metrics": {
            "mean_gradient": round(mean_grad, 2),
            "flood_fraction": round(flood_frac, 3),
            "fire_fraction": round(fire_frac, 3),
            "rubble_fraction": round(rubble_frac, 3),
            "cloud_fraction": round(cloud_frac, 3),
            "slide_fraction": round(slide_frac, 3),
            "vegetation_fraction": round(veg_frac, 3),
        },
        "extracted_boxes": extracted_boxes,
    }


# ---------------------------------------------------------------------------
# Synthetic Annotated UAV Frame Generator (Pillow)
# ---------------------------------------------------------------------------

_SYNTHETIC_TERRAIN_CACHE: Dict[Tuple[ScenarioName, str], Image.Image] = {}
_SYNTHETIC_FRAME_CACHE: Dict[Tuple[Any, ...], str] = {}


def _draw_detection_overlays(
    canvas: Image.Image,
    detections: List[DetectionRecord],
    src_w: int,
    src_h: int,
    header_text: str,
    footer_text: str,
) -> str:
    """Draw clean tactical bounding boxes, persistent track IDs, and HUD strip onto an image."""
    w, h = canvas.size
    sx = w / max(1, src_w)
    sy = h / max(1, src_h)
    draw = ImageDraw.Draw(canvas)

    # Top and bottom semi-opaque HUD bands
    draw.rectangle([0, 0, w, 24], fill=(10, 16, 30))
    draw.text((8, 6), header_text[:92], fill=(226, 232, 240))

    for det in detections:
        x1 = int(det.bbox[0] * sx)
        y1 = int(det.bbox[1] * sy)
        x2 = int(det.bbox[2] * sx)
        y2 = int(det.bbox[3] * sy)
        y1 = max(26, y1)
        y2 = min(h - 26, max(y1 + 18, y2))

        if det.confidence < CONFIDENCE_CHALLENGE_THRESHOLD:
            color = (251, 191, 36)  # Amber challenge
            tag = f"{det.track_id} [LOW {det.confidence:.2f} - RECHECK]"
        elif det.sar_damage_score >= 3:
            color = (248, 113, 113)  # Coral-red critical
            tag = f"{det.track_id} SAR:{det.sar_damage_score} ({det.confidence:.2f})"
        else:
            color = (56, 189, 248)  # Cyan nominal/moderate
            tag = f"{det.track_id} SAR:{det.sar_damage_score} ({det.confidence:.2f})"

        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        label_w = min(w - x1 - 4, max(120, len(tag) * 6 + 10))
        label_y = max(26, y1 - 15)
        draw.rectangle([x1, label_y, x1 + label_w, label_y + 14], fill=(15, 23, 42))
        draw.text((x1 + 4, label_y + 2), tag[:36], fill=color)

    draw.rectangle([0, h - 22, w, h], fill=(10, 16, 30))
    draw.text((8, h - 16), footer_text[:96], fill=(148, 163, 184))

    buf = io.BytesIO()
    canvas.save(buf, format="PNG", compress_level=2)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _get_synthetic_terrain_base(scenario_id: ScenarioName, timestep: str) -> Image.Image:
    """Build or return cached synthetic aerial terrain canvas for (scenario_id, timestep)."""
    cache_key = (scenario_id, timestep)
    cached = _SYNTHETIC_TERRAIN_CACHE.get(cache_key)
    if cached is not None:
        return cached.copy()

    w, h = 640, 360
    rng = np.random.default_rng({"Before": 10, "T+15m": 20, "T+30m": 30, "T+60m": 40}.get(timestep, 50))
    severity = {"Before": 0.0, "T+15m": 0.35, "T+30m": 0.68, "T+60m": 1.0}.get(timestep, 0.7)

    base = np.empty((h, w, 3), dtype=np.uint8)
    if scenario_id == "chennai_flood_sar":
        base[:, :] = (34, 48, 42)
    elif scenario_id == "earthquake_collapse":
        base[:, :] = (54, 56, 60)
    else:
        base[:, :] = (32, 46, 56)

    noise = rng.integers(-6, 7, size=(h, w, 3), dtype=np.int16)
    arr16 = base.astype(np.int16)
    arr16 += noise
    np.clip(arr16, 0, 255, out=arr16)
    img = Image.fromarray(arr16.astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)

    # Draw urban block grids & arterial roads
    for gx in range(40, w, 90):
        draw.line([(gx, 24), (gx, h - 22)], fill=(76, 86, 102), width=6)
    for gy in range(60, h - 22, 82):
        draw.line([(0, gy), (w, gy)], fill=(86, 98, 114), width=8)
    for bx in range(55, w - 50, 90):
        for by in range(74, h - 55, 82):
            draw.rectangle([bx, by, bx + 54, by + 42], fill=(64, 74, 88), outline=(92, 106, 124))

    # Temporal disaster evolution overlays
    if scenario_id == "chennai_flood_sar":
        river_half = int(26 + severity * 105)
        draw.polygon(
            [
                (0, 150 - river_half // 2),
                (w, 120 - river_half // 2),
                (w, 165 + river_half),
                (0, 195 + river_half),
            ],
            fill=(24, 72, 112) if severity > 0.2 else (28, 84, 108),
        )
        if severity > 0.3:
            draw.ellipse([120, 165, 340, 310], fill=(32, 82, 122))
    elif scenario_id == "earthquake_collapse":
        if severity > 0.2:
            for cx, cy, rad in [(210, 150, int(25 + severity * 40)), (440, 200, int(20 + severity * 36))]:
                draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=(116, 108, 98))
                for k in range(0, 360, 45):
                    dx = int(math.cos(math.radians(k)) * rad * 0.9)
                    dy = int(math.sin(math.radians(k)) * rad * 0.9)
                    draw.line([(cx, cy), (cx + dx, cy + dy)], fill=(156, 144, 130), width=2)
    else:
        coast_x = int(520 - severity * 165)
        draw.polygon([(coast_x, 24), (w, 24), (w, h - 22), (coast_x - 45, h - 22)], fill=(26, 78, 120))
        if severity > 0.25:
            for band in range(3):
                y_off = 65 + band * 85
                draw.arc([coast_x - 90, y_off, w + 40, y_off + 70], 120, 260, fill=(190, 212, 232), width=3)

    _SYNTHETIC_TERRAIN_CACHE[cache_key] = img
    return img.copy()


def generate_synthetic_uav_frame(
    scenario_id: ScenarioName,
    timestep: str,
    detections: List[DetectionRecord],
    telemetry: GNSSTelemetry,
    mean_error_m: float,
) -> str:
    """Render an offline synthetic aerial UAV/SAR image annotated with detections."""
    det_sig = tuple(
        (d.track_id, tuple(d.bbox), d.confidence, d.sar_damage_score) for d in detections
    )
    frame_key = (
        scenario_id,
        timestep,
        round(mean_error_m, 2),
        telemetry.lat,
        telemetry.lon,
        telemetry.altitude_m,
        telemetry.pitch_deg,
        telemetry.sensor_width_px,
        telemetry.sensor_height_px,
        det_sig,
    )
    cached_b64 = _SYNTHETIC_FRAME_CACHE.get(frame_key)
    if cached_b64 is not None:
        return cached_b64

    img = _get_synthetic_terrain_base(scenario_id, timestep)
    header = f"UAV STREAM | {scenario_id.upper()} | STEP: {timestep} | ALT: {telemetry.altitude_m:.0f}m"
    footer = (
        f"GNSS {telemetry.lat:.4f}N, {telemetry.lon:.4f}E | "
        f"PITCH {telemetry.pitch_deg:.0f}deg | GEOREF MEAN ERR: {mean_error_m:.2f}m (TARGET <=10m)"
    )
    encoded = _draw_detection_overlays(
        img,
        detections,
        telemetry.sensor_width_px,
        telemetry.sensor_height_px,
        header,
        footer,
    )
    if len(_SYNTHETIC_FRAME_CACHE) >= 64:
        _SYNTHETIC_FRAME_CACHE.pop(next(iter(_SYNTHETIC_FRAME_CACHE)))
    _SYNTHETIC_FRAME_CACHE[frame_key] = encoded
    return encoded


def annotate_uploaded_image(
    image_bytes: bytes,
    detections: List[DetectionRecord],
    classification: Dict[str, Any],
    telemetry: GNSSTelemetry,
    mean_error_m: float,
) -> str:
    """Annotate an uploaded user frame with detected bboxes, track IDs, and class badge."""
    with Image.open(io.BytesIO(image_bytes)) as img_raw:
        rgb = img_raw.convert("RGB")
        orig_w, orig_h = rgb.size
        target_w = min(840, max(480, orig_w))
        target_h = int(round(orig_h * (target_w / max(1, orig_w))))
        target_h = max(300, min(540, target_h))
        resized = rgb.resize((target_w, target_h), Image.Resampling.BILINEAR)

    header = (
        f"UPLOAD ANALYZED | CLASS: {classification['disaster_type'].upper()} "
        f"({classification['confidence']:.2f}) | SRC: {classification['classifier_source']}"
    )
    footer = f"GNSS {telemetry.lat:.4f}N, {telemetry.lon:.4f}E | GEOREF MEAN ERR: {mean_error_m:.2f}m"
    return _draw_detection_overlays(resized, detections, orig_w, orig_h, header, footer)


# ---------------------------------------------------------------------------
# 3 Built-In Multi-Temporal Offline Scenarios
# ---------------------------------------------------------------------------

def _scenario_definitions() -> Dict[ScenarioName, Dict[str, Any]]:
    """Preconfigured offline scenarios for Chennai Flood, Earthquake, and Coastal Cyclone."""
    return {
        "chennai_flood_sar": {
            "title": "Chennai Northeast Monsoon Flash Flood (SAR + UAV)",
            "disaster_type": "flood",
            "description": (
                "Adyar river & Velachery basin surge during severe Northeast Monsoon rainfall. "
                "Multi-temporal SAR and UAV passes track submerged roads, school shelter isolation, and boat dispatches."
            ),
            "telemetry": GNSSTelemetry(
                lat=13.0055,
                lon=80.2360,
                altitude_m=125.0,
                pitch_deg=-86.0,
                yaw_deg=12.0,
                roll_deg=1.2,
            ),
            "initial_blocked_by_step": {
                "Before": [],
                "T+15m": ["edge_kottur_adyar"],
                "T+30m": ["edge_kottur_adyar", "edge_guindy_velachery"],
                "T+60m": ["edge_kottur_adyar", "edge_guindy_velachery", "edge_adyar_velachery"],
            },
            "zones": [
                {
                    "zone_id": "zone_velachery",
                    "name": "Velachery Basin & Govt School Shelter",
                    "center_lat": 12.9791,
                    "center_lon": 80.2209,
                    "radius_m": 1200.0,
                    "features": [0.95, 0.92, 0.88, 0.90, 0.86, 0.82],
                    "pop_density": 29400,
                    "est_pop": 48200,
                    "facilities": ["Velachery Govt High School Shelter", "Primary Substation"],
                    "drivers": ["Severe low-lying basin inundation", "School shelter surrounded by 1.4m water", "High residential density"],
                    "target_node": "sch_velachery",
                    "origin_node": "hub_guindy",
                    "primary_need": "NDRF Swift-Water Boats + Medical Evacuation",
                },
                {
                    "zone_id": "zone_kotturpuram",
                    "name": "Kotturpuram Adyar River Corridor",
                    "center_lat": 13.0165,
                    "center_lon": 80.2421,
                    "radius_m": 950.0,
                    "features": [0.90, 0.84, 0.82, 0.96, 0.78, 0.75],
                    "pop_density": 21800,
                    "est_pop": 31500,
                    "facilities": ["Kotturpuram Bridge", "Fortis Malar Hospital Adyar"],
                    "drivers": ["Adyar riverbank overflow", "Arterial bridge submergence", "Hospital access corridor threat"],
                    "target_node": "hosp_malar",
                    "origin_node": "hub_egmore",
                    "primary_need": "Amphibious Rescue & Bridge Flood Diversion",
                },
                {
                    "zone_id": "zone_saidapet",
                    "name": "Saidapet Low-Lying Settlement",
                    "center_lat": 13.0213,
                    "center_lon": 80.2231,
                    "radius_m": 850.0,
                    "features": [0.76, 0.72, 0.70, 0.78, 0.68, 0.64],
                    "pop_density": 24600,
                    "est_pop": 35100,
                    "facilities": ["Saidapet Anna Shelter"],
                    "drivers": ["Stormwater backflow along Adyar bank", "Dense ground-floor housing"],
                    "target_node": "shl_saidapet",
                    "origin_node": "hub_guindy",
                    "primary_need": "High-Clearance Relief Truck + Pump Crew",
                },
                {
                    "zone_id": "zone_annanagar",
                    "name": "Anna Nagar Elevated Relief Sector",
                    "center_lat": 13.0850,
                    "center_lon": 80.2101,
                    "radius_m": 900.0,
                    "features": [0.35, 0.25, 0.30, 0.20, 0.55, 0.25],
                    "pop_density": 14200,
                    "est_pop": 22000,
                    "facilities": ["Anna Nagar Relief Camp"],
                    "drivers": ["Localized street ponding only", "Good drainage elevation"],
                    "target_node": "shl_anna_nagar",
                    "origin_node": "hub_egmore",
                    "primary_need": "Staging & Medical Triage Support",
                },
            ],
            "tracks_by_step": {
                "Before": [
                    {"track_id": "TRK-101", "object_class": "school_compound", "zone_id": "zone_velachery", "lat": 12.9794, "lon": 80.2206, "conf": 0.94, "sar": 0, "status": "baseline_clear"},
                    {"track_id": "TRK-102", "object_class": "river_bridge_deck", "zone_id": "zone_kotturpuram", "lat": 13.0168, "lon": 80.2423, "conf": 0.92, "sar": 0, "status": "baseline_clear"},
                    {"track_id": "TRK-103", "object_class": "shelter_approach", "zone_id": "zone_saidapet", "lat": 13.0211, "lon": 80.2233, "conf": 0.91, "sar": 0, "status": "baseline_clear"},
                    {"track_id": "TRK-104", "object_class": "hospital_access_pad", "zone_id": "zone_kotturpuram", "lat": 13.0094, "lon": 80.2577, "conf": 0.95, "sar": 0, "status": "baseline_clear"},
                ],
                "T+15m": [
                    {"track_id": "TRK-101", "object_class": "rising_water_perimeter", "zone_id": "zone_velachery", "lat": 12.9792, "lon": 80.2208, "conf": 0.87, "sar": 2, "status": "water_encroaching"},
                    {"track_id": "TRK-102", "object_class": "flooded_bridge_approach", "zone_id": "zone_kotturpuram", "lat": 13.0165, "lon": 80.2421, "conf": 0.84, "sar": 3, "status": "passability_degraded"},
                    {"track_id": "TRK-103", "object_class": "drain_overflow_cluster", "zone_id": "zone_saidapet", "lat": 13.0213, "lon": 80.2231, "conf": 0.79, "sar": 2, "status": "rising_runoff"},
                    {"track_id": "TRK-105", "object_class": "dark_flood_pocket_shadow", "zone_id": "zone_annanagar", "lat": 13.0846, "lon": 80.2104, "conf": 0.46, "sar": 2, "status": "ambiguous_shadow"},
                ],
                "T+30m": [
                    {"track_id": "TRK-101", "object_class": "stranded_school_civilians", "zone_id": "zone_velachery", "lat": 12.9791, "lon": 80.2209, "conf": 0.89, "sar": 3, "status": "urgent_evacuation"},
                    {"track_id": "TRK-102", "object_class": "submerged_vehicle_convoy", "zone_id": "zone_kotturpuram", "lat": 13.0163, "lon": 80.2419, "conf": 0.86, "sar": 3, "status": "road_severed"},
                    {"track_id": "TRK-103", "object_class": "inundated_housing_block", "zone_id": "zone_saidapet", "lat": 13.0215, "lon": 80.2229, "conf": 0.82, "sar": 3, "status": "water_depth_1m"},
                    {"track_id": "TRK-104", "object_class": "hospital_triage_staging", "zone_id": "zone_kotturpuram", "lat": 13.0094, "lon": 80.2577, "conf": 0.91, "sar": 1, "status": "operational"},
                    {"track_id": "TRK-105", "object_class": "specular_water_glare_target", "zone_id": "zone_saidapet", "lat": 13.0226, "lon": 80.2248, "conf": 0.44, "sar": 3, "status": "low_confidence_alert"},
                ],
                "T+60m": [
                    {"track_id": "TRK-101", "object_class": "rooftop_school_evacuees", "zone_id": "zone_velachery", "lat": 12.9791, "lon": 80.2209, "conf": 0.92, "sar": 4, "status": "critical_golden_hour"},
                    {"track_id": "TRK-102", "object_class": "submerged_bridge_span", "zone_id": "zone_kotturpuram", "lat": 13.0165, "lon": 80.2421, "conf": 0.90, "sar": 4, "status": "impassable"},
                    {"track_id": "TRK-103", "object_class": "stranded_family_cluster", "zone_id": "zone_saidapet", "lat": 13.0213, "lon": 80.2231, "conf": 0.85, "sar": 3, "status": "boat_needed"},
                    {"track_id": "TRK-104", "object_class": "hospital_generator_perimeter", "zone_id": "zone_kotturpuram", "lat": 13.0094, "lon": 80.2577, "conf": 0.93, "sar": 2, "status": "backup_power"},
                    {"track_id": "TRK-105", "object_class": "cloud_shadow_rooftop_distress", "zone_id": "zone_velachery", "lat": 12.9815, "lon": 80.2236, "conf": 0.42, "sar": 3, "status": "low_confidence_alert"},
                ],
            },
        },
        "earthquake_collapse": {
            "title": "Central Chennai M5.8 Urban Seismic Rupture",
            "disaster_type": "earthquake",
            "description": (
                "Shallow urban tremor damaging older masonry structures in T. Nagar and Saidapet, "
                "causing bridge deck cracking and urgent USAR structural extraction."
            ),
            "telemetry": GNSSTelemetry(
                lat=13.0410,
                lon=80.2365,
                altitude_m=118.0,
                pitch_deg=-88.0,
                yaw_deg=-8.0,
                roll_deg=-0.8,
            ),
            "initial_blocked_by_step": {
                "Before": [],
                "T+15m": ["edge_apollo_tnagar"],
                "T+30m": ["edge_apollo_tnagar", "edge_saidapet_guindy"],
                "T+60m": ["edge_apollo_tnagar", "edge_saidapet_guindy", "edge_tnagar_mylapore"],
            },
            "zones": [
                {
                    "zone_id": "zone_tnagar",
                    "name": "T. Nagar Commercial & Residential Core",
                    "center_lat": 13.0418,
                    "center_lon": 80.2341,
                    "radius_m": 1100.0,
                    "features": [0.85, 0.78, 0.86, 0.30, 0.96, 0.94],
                    "pop_density": 33500,
                    "est_pop": 56000,
                    "facilities": ["Panagal Park Staging", "Apollo Hospital Greams Rd"],
                    "drivers": ["Unreinforced masonry building collapse", "Extreme daytime population density", "Fallen facade debris blocking lanes"],
                    "target_node": "hosp_apollo",
                    "origin_node": "hub_egmore",
                    "primary_need": "USAR Heavy Urban Rescue + Trauma Ambulances",
                },
                {
                    "zone_id": "zone_saidapet_eq",
                    "name": "Saidapet Overpass & School Sector",
                    "center_lat": 13.0213,
                    "center_lon": 80.2231,
                    "radius_m": 950.0,
                    "features": [0.78, 0.74, 0.72, 0.45, 0.85, 0.88],
                    "pop_density": 24800,
                    "est_pop": 36200,
                    "facilities": ["Saidapet Anna Shelter", "Maraimalai Bridge"],
                    "drivers": ["Bridge abutment shear crack", "School evacuation assembly point"],
                    "target_node": "shl_saidapet",
                    "origin_node": "hub_guindy",
                    "primary_need": "Structural Engineering Inspection + Medical Triage",
                },
                {
                    "zone_id": "zone_mylapore_eq",
                    "name": "Mylapore Heritage & School Block",
                    "center_lat": 13.0339,
                    "center_lon": 80.2676,
                    "radius_m": 900.0,
                    "features": [0.62, 0.54, 0.65, 0.40, 0.74, 0.68],
                    "pop_density": 22400,
                    "est_pop": 29800,
                    "facilities": ["Mylapore Lady Sivaswami School"],
                    "drivers": ["Moderate plaster/parapet spalling", "Narrow heritage street debris"],
                    "target_node": "sch_mylapore",
                    "origin_node": "hub_egmore",
                    "primary_need": "Light Rescue Squad + Ambulance Standby",
                },
                {
                    "zone_id": "zone_chromepet_eq",
                    "name": "Chromepet Southern Corridor",
                    "center_lat": 12.9516,
                    "center_lon": 80.1462,
                    "radius_m": 950.0,
                    "features": [0.28, 0.25, 0.30, 0.15, 0.48, 0.32],
                    "pop_density": 13500,
                    "est_pop": 19500,
                    "facilities": ["Tambaram Air/Relief Depot"],
                    "drivers": ["Minor tremor impact", "Clear arterial GST corridor"],
                    "target_node": "jnc_chromepet",
                    "origin_node": "hub_tambaram",
                    "primary_need": "Logistics Staging Relay",
                },
            ],
            "tracks_by_step": {
                "Before": [
                    {"track_id": "TRK-201", "object_class": "commercial_block", "zone_id": "zone_tnagar", "lat": 13.0418, "lon": 80.2341, "conf": 0.95, "sar": 0, "status": "baseline_intact"},
                    {"track_id": "TRK-202", "object_class": "overpass_span", "zone_id": "zone_saidapet_eq", "lat": 13.0145, "lon": 80.2220, "conf": 0.93, "sar": 0, "status": "baseline_intact"},
                    {"track_id": "TRK-203", "object_class": "school_courtyard", "zone_id": "zone_mylapore_eq", "lat": 13.0339, "lon": 80.2676, "conf": 0.94, "sar": 0, "status": "baseline_intact"},
                ],
                "T+15m": [
                    {"track_id": "TRK-201", "object_class": "pancake_structural_collapse", "zone_id": "zone_tnagar", "lat": 13.0419, "lon": 80.2344, "conf": 0.88, "sar": 4, "status": "entrapment_suspected"},
                    {"track_id": "TRK-202", "object_class": "bridge_pier_spalling", "zone_id": "zone_saidapet_eq", "lat": 13.0145, "lon": 80.2220, "conf": 0.82, "sar": 3, "status": "structural_restrict"},
                    {"track_id": "TRK-204", "object_class": "dust_obscured_rooftop", "zone_id": "zone_tnagar", "lat": 13.0436, "lon": 80.2328, "conf": 0.47, "sar": 3, "status": "low_confidence_dust"},
                ],
                "T+30m": [
                    {"track_id": "TRK-201", "object_class": "collapsed_4story_annex", "zone_id": "zone_tnagar", "lat": 13.0418, "lon": 80.2341, "conf": 0.91, "sar": 4, "status": "active_usar_site"},
                    {"track_id": "TRK-202", "object_class": "severed_overpass_deck", "zone_id": "zone_saidapet_eq", "lat": 13.0145, "lon": 80.2220, "conf": 0.87, "sar": 3, "status": "impassable"},
                    {"track_id": "TRK-203", "object_class": "evacuated_school_assembly", "zone_id": "zone_mylapore_eq", "lat": 13.0339, "lon": 80.2676, "conf": 0.89, "sar": 2, "status": "triage_open_air"},
                    {"track_id": "TRK-204", "object_class": "blue_tarp_debris_anomaly", "zone_id": "zone_saidapet_eq", "lat": 13.0229, "lon": 80.2252, "conf": 0.48, "sar": 3, "status": "low_confidence_tarpaulin"},
                ],
                "T+60m": [
                    {"track_id": "TRK-201", "object_class": "critical_rubble_void_pocket", "zone_id": "zone_tnagar", "lat": 13.0418, "lon": 80.2341, "conf": 0.93, "sar": 4, "status": "golden_hour_critical"},
                    {"track_id": "TRK-202", "object_class": "cracked_bridge_approach", "zone_id": "zone_saidapet_eq", "lat": 13.0145, "lon": 80.2220, "conf": 0.90, "sar": 3, "status": "closed_to_heavy"},
                    {"track_id": "TRK-203", "object_class": "school_medical_camp", "zone_id": "zone_mylapore_eq", "lat": 13.0339, "lon": 80.2676, "conf": 0.91, "sar": 2, "status": "stabilized"},
                    {"track_id": "TRK-204", "object_class": "aftershock_dust_signature", "zone_id": "zone_tnagar", "lat": 13.0402, "lon": 80.2361, "conf": 0.45, "sar": 3, "status": "low_confidence_dust"},
                ],
            },
        },
        "coastal_cyclone": {
            "title": "Bay of Bengal Severe Cyclone Landfall (Marina - Mylapore)",
            "disaster_type": "cyclone",
            "description": (
                "Category-3 coastal cyclone storm surge with 125 km/h gusts snapping power corridors "
                "and flooding coastal shelters along Marina Foreshore, Mylapore, and Adyar."
            ),
            "telemetry": GNSSTelemetry(
                lat=13.0355,
                lon=80.2665,
                altitude_m=132.0,
                pitch_deg=-84.0,
                yaw_deg=18.0,
                roll_deg=2.1,
            ),
            "initial_blocked_by_step": {
                "Before": [],
                "T+15m": ["edge_rgggh_marina"],
                "T+30m": ["edge_rgggh_marina", "edge_marina_mylapore"],
                "T+60m": ["edge_rgggh_marina", "edge_marina_mylapore", "edge_mylapore_malar"],
            },
            "zones": [
                {
                    "zone_id": "zone_marina",
                    "name": "Marina Foreshore & Coastal Hamlets",
                    "center_lat": 13.0500,
                    "center_lon": 80.2824,
                    "radius_m": 1150.0,
                    "features": [0.96, 0.90, 0.92, 0.98, 0.80, 0.78],
                    "pop_density": 27100,
                    "est_pop": 41200,
                    "facilities": ["Marina Foreshore", "Rajiv Gandhi Govt Hospital"],
                    "drivers": ["2.1m coastal storm surge", "125 km/h wind corridor exposure", "Downed power lines on coastal road"],
                    "target_node": "hosp_rgggh",
                    "origin_node": "hub_egmore",
                    "primary_need": "Amphibious Cyclone Rescue + Trauma Medical Relay",
                },
                {
                    "zone_id": "zone_mylapore_cyc",
                    "name": "Mylapore School Shelter & Tank Ward",
                    "center_lat": 13.0339,
                    "center_lon": 80.2676,
                    "radius_m": 950.0,
                    "features": [0.88, 0.75, 0.80, 0.84, 0.88, 0.74],
                    "pop_density": 30200,
                    "est_pop": 44500,
                    "facilities": ["Mylapore Lady Sivaswami School"],
                    "drivers": ["Roof sheet uplift at school shelter", "Dense residential zone cut off by fallen trees"],
                    "target_node": "sch_mylapore",
                    "origin_node": "hub_egmore",
                    "primary_need": "Cyclone Saw/Clearance Crew + Boat Evacuation",
                },
                {
                    "zone_id": "zone_adyar_cyc",
                    "name": "Adyar Estuary & Hospital Precinct",
                    "center_lat": 13.0094,
                    "center_lon": 80.2577,
                    "radius_m": 950.0,
                    "features": [0.80, 0.76, 0.78, 0.90, 0.82, 0.72],
                    "pop_density": 19500,
                    "est_pop": 28400,
                    "facilities": ["Fortis Malar Hospital Adyar"],
                    "drivers": ["Tidal surge locking estuary outflow", "Hospital road debris"],
                    "target_node": "hosp_malar",
                    "origin_node": "hub_guindy",
                    "primary_need": "Power Restoration + Emergency Ambulance Escort",
                },
                {
                    "zone_id": "zone_sholinganallur_cyc",
                    "name": "Sholinganallur OMR Southern Gate",
                    "center_lat": 12.9010,
                    "center_lon": 80.2279,
                    "radius_m": 1000.0,
                    "features": [0.42, 0.35, 0.40, 0.45, 0.52, 0.38],
                    "pop_density": 11800,
                    "est_pop": 18200,
                    "facilities": ["OMR Relief Staging"],
                    "drivers": ["Outer rainband gusts only", "Passable IT expressway"],
                    "target_node": "jnc_sholinganallur",
                    "origin_node": "hub_tambaram",
                    "primary_need": "Reserve Cyclone Relief Convoy",
                },
            ],
            "tracks_by_step": {
                "Before": [
                    {"track_id": "TRK-301", "object_class": "coastal_hamlet_row", "zone_id": "zone_marina", "lat": 13.0502, "lon": 80.2818, "conf": 0.93, "sar": 0, "status": "pre_landfall"},
                    {"track_id": "TRK-302", "object_class": "shelter_roof_span", "zone_id": "zone_mylapore_cyc", "lat": 13.0339, "lon": 80.2676, "conf": 0.95, "sar": 0, "status": "pre_landfall"},
                    {"track_id": "TRK-303", "object_class": "estuary_hospital_road", "zone_id": "zone_adyar_cyc", "lat": 13.0094, "lon": 80.2577, "conf": 0.92, "sar": 0, "status": "pre_landfall"},
                ],
                "T+15m": [
                    {"track_id": "TRK-301", "object_class": "storm_surge_incursion", "zone_id": "zone_marina", "lat": 13.0500, "lon": 80.2824, "conf": 0.85, "sar": 3, "status": "surge_rising"},
                    {"track_id": "TRK-302", "object_class": "uprooted_tree_barricade", "zone_id": "zone_mylapore_cyc", "lat": 13.0342, "lon": 80.2681, "conf": 0.81, "sar": 2, "status": "road_obstructed"},
                    {"track_id": "TRK-304", "object_class": "sea_spray_foam_anomaly", "zone_id": "zone_marina", "lat": 13.0521, "lon": 80.2804, "conf": 0.45, "sar": 3, "status": "low_confidence_spray"},
                ],
                "T+30m": [
                    {"track_id": "TRK-301", "object_class": "flooded_fisher_settlement", "zone_id": "zone_marina", "lat": 13.0500, "lon": 80.2824, "conf": 0.88, "sar": 4, "status": "evacuation_critical"},
                    {"track_id": "TRK-302", "object_class": "damaged_school_shelter_wing", "zone_id": "zone_mylapore_cyc", "lat": 13.0339, "lon": 80.2676, "conf": 0.84, "sar": 3, "status": "roof_compromised"},
                    {"track_id": "TRK-303", "object_class": "downed_feeder_pylon", "zone_id": "zone_adyar_cyc", "lat": 13.0094, "lon": 80.2577, "conf": 0.86, "sar": 3, "status": "power_hazard"},
                    {"track_id": "TRK-304", "object_class": "wind_sheared_cloud_false_target", "zone_id": "zone_mylapore_cyc", "lat": 13.0358, "lon": 80.2699, "conf": 0.43, "sar": 3, "status": "low_confidence_cloud"},
                ],
                "T+60m": [
                    {"track_id": "TRK-301", "object_class": "isolated_coastal_cluster", "zone_id": "zone_marina", "lat": 13.0500, "lon": 80.2824, "conf": 0.90, "sar": 4, "status": "golden_hour_urgent"},
                    {"track_id": "TRK-302", "object_class": "stranded_school_shelter", "zone_id": "zone_mylapore_cyc", "lat": 13.0339, "lon": 80.2676, "conf": 0.89, "sar": 4, "status": "needs_immediate_relief"},
                    {"track_id": "TRK-303", "object_class": "estuary_road_washout", "zone_id": "zone_adyar_cyc", "lat": 13.0094, "lon": 80.2577, "conf": 0.87, "sar": 3, "status": "detour_active"},
                    {"track_id": "TRK-304", "object_class": "storm_glare_debris_cluster", "zone_id": "zone_marina", "lat": 13.0480, "lon": 80.2792, "conf": 0.46, "sar": 3, "status": "low_confidence_glare"},
                ],
            },
        },
    }


# ---------------------------------------------------------------------------
# The 8-Agent First Hour Pipeline (Sequential Typed State Dict)
# ---------------------------------------------------------------------------

def _ts_str(elapsed_min: int) -> str:
    return f"2026-12-01T10:{elapsed_min:02d}:00+05:30"


def agent_sentinel(state: PipelineState) -> PipelineState:
    """Agent 1: Weighted-hazard NumPy model scoring zones and flagging Extra Surveillance."""
    zones: List[SurveillanceZone] = []
    extra_names: List[str] = []
    ts = _ts_str(state["elapsed_minutes"])

    for zc in state["zone_configs"]:
        score, tier, extra, interval = score_sentinel_zone_hazard(zc["features"])
        zone = SurveillanceZone(
            zone_id=zc["zone_id"],
            name=zc["name"],
            center_lat=zc["center_lat"],
            center_lon=zc["center_lon"],
            radius_m=zc["radius_m"],
            hazard_score=score,
            risk_tier=tier,  # type: ignore[arg-type]
            extra_surveillance=extra,
            patrol_interval_min=interval,
            population_density_per_km2=zc["pop_density"],
            estimated_population=zc["est_pop"],
            vulnerable_facilities=zc["facilities"],
            sentinel_drivers=zc["drivers"],
        )
        zones.append(zone)
        if extra:
            extra_names.append(zone.name)
        state["zone_reasoning"].setdefault(zone.zone_id, []).append(
            {
                "agent": "Sentinel",
                "summary": (
                    f"Hazard score {score:.2f} ({tier}). "
                    + (f"Flagged for EXTRA SURVEILLANCE every {interval}m." if extra else f"Routine patrol ({interval}m).")
                ),
            }
        )

    state["surveillance_zones"] = zones
    state["debate_feed"].append(
        AgentDebateEntry(
            entry_id=f"deb-sentinel-{state['timestep']}",
            agent_name="Sentinel",
            role_badge="HAZARD ML",
            severity="warning" if extra_names else "info",
            message=(
                f"Weighted hazard model flagged {len(extra_names)} high-risk zones for Extra Surveillance "
                f"(10-min UAV/satellite cadence): {', '.join(extra_names) if extra_names else 'None'}."
            ),
            timestamp=ts,
        )
    )
    return state


def agent_scout(state: PipelineState) -> PipelineState:
    """Agent 2: Persistent object tracking (TRK-xxx) across multi-temporal frames."""
    telemetry = state["telemetry"]
    tracks: List[Dict[str, Any]] = []
    ts = _ts_str(state["elapsed_minutes"])

    for raw in state["raw_observations"]:
        if "bbox" in raw:
            bbox = list(raw["bbox"])
            u = (bbox[0] + bbox[2]) * 0.5
            v = (bbox[1] + bbox[3]) * 0.5
        else:
            u, v = project_ground_to_pixel(raw["lat"], raw["lon"], telemetry)
            u_clamped = max(36.0, min(telemetry.sensor_width_px - 36.0, u))
            v_clamped = max(36.0, min(telemetry.sensor_height_px - 36.0, v))
            bbox = [int(u_clamped - 34), int(v_clamped - 26), int(u_clamped + 34), int(v_clamped + 26)]
            u, v = u_clamped, v_clamped

        tracks.append(
            {
                **raw,
                "u": u,
                "v": v,
                "bbox": bbox,
            }
        )
        state["zone_reasoning"].setdefault(raw["zone_id"], []).append(
            {
                "agent": "Scout",
                "summary": f"Maintained persistent track {raw['track_id']} ({raw['object_class']}, conf={raw['conf']:.2f}).",
            }
        )

    state["scout_tracks"] = tracks
    track_ids = ", ".join(t["track_id"] for t in tracks)
    state["debate_feed"].append(
        AgentDebateEntry(
            entry_id=f"deb-scout-{state['timestep']}",
            agent_name="Scout",
            role_badge="TRACKER",
            severity="info",
            message=f"Tracked {len(tracks)} persistent signatures at {state['timestep']}: {track_ids}.",
            timestamp=ts,
        )
    )
    return state


def agent_surveyor(state: PipelineState) -> PipelineState:
    """Agent 3: Pure-NumPy pinhole-camera georeferencing + GCP Scorecard."""
    telemetry = state["telemetry"]
    ts = _ts_str(state["elapsed_minutes"])
    detections: List[DetectionRecord] = []

    for trk in state["scout_tracks"]:
        est_lat, est_lon, err_r = georeference_pixel(trk["u"], trk["v"], telemetry)
        # Keep true world coordinate close while proving pinhole pipeline + realistic error radius
        det_lat = trk.get("lat", est_lat)
        det_lon = trk.get("lon", est_lon)
        if "lat" not in trk:
            det_lat, det_lon = est_lat, est_lon
        detections.append(
            DetectionRecord(
                track_id=trk["track_id"],
                object_class=trk["object_class"],
                disaster_type=state["disaster_type"],
                bbox=trk["bbox"],
                lat=round(float(det_lat), 6),
                lon=round(float(det_lon), 6),
                error_radius_m=err_r,
                confidence=round(float(trk["conf"]), 2),
                timestamp=ts,
                zone_id=trk["zone_id"],
                sar_damage_score=int(trk.get("sar", 0)),
                status_label=str(trk.get("status", "active")),
            )
        )
        state["zone_reasoning"].setdefault(trk["zone_id"], []).append(
            {
                "agent": "Surveyor",
                "summary": f"Georeferenced {trk['track_id']} to ({det_lat:.5f}, {det_lon:.5f}) +/- {err_r:.2f}m.",
            }
        )

    gcps = build_default_chennai_gcps(telemetry.lat, telemetry.lon)
    scorecard = evaluate_georef_scorecard(gcps, telemetry, seed=42 + state["elapsed_minutes"])
    state["detections"] = detections
    state["georef_scorecard"] = scorecard
    state["debate_feed"].append(
        AgentDebateEntry(
            entry_id=f"deb-surveyor-{state['timestep']}",
            agent_name="Surveyor",
            role_badge="GEOREF",
            severity="info" if scorecard.passes_target else "warning",
            message=(
                f"Pinhole ray-to-ground projection calibrated across {scorecard.gcp_count} GCPs: "
                f"Mean error {scorecard.mean_error_m:.2f}m (p95 {scorecard.p95_error_m:.2f}m, target <= 10.0m)."
            ),
            timestamp=ts,
        )
    )
    return state


def agent_assessor(state: PipelineState) -> PipelineState:
    """Agent 4: Multi-temporal Before/After delta & SAR 0-4 structural/inundation scoring."""
    ts = _ts_str(state["elapsed_minutes"])
    zone_max_sar: Dict[str, int] = {z.zone_id: 0 for z in state["surveillance_zones"]}
    for det in state["detections"]:
        zone_max_sar[det.zone_id] = max(zone_max_sar.get(det.zone_id, 0), det.sar_damage_score)

    state["sar_scores_by_zone"] = zone_max_sar
    severe_zones = [zid for zid, s in zone_max_sar.items() if s >= 3]
    for zid, s in zone_max_sar.items():
        state["zone_reasoning"].setdefault(zid, []).append(
            {
                "agent": "Assessor",
                "summary": f"Before/After SAR delta at {state['timestep']}: max damage score {s}/4.",
            }
        )

    state["debate_feed"].append(
        AgentDebateEntry(
            entry_id=f"deb-assessor-{state['timestep']}",
            agent_name="Assessor",
            role_badge="SAR 0-4",
            severity="critical" if severe_zones else "info",
            message=(
                f"Before vs. {state['timestep']} SAR assessment complete: "
                f"{len(severe_zones)} zones at major/catastrophic damage (SAR >= 3/4)."
            ),
            timestamp=ts,
        )
    )
    return state


def agent_pathfinder(state: PipelineState) -> PipelineState:
    """Agent 5: Pure-Python Dijkstra road routing avoiding live blocked segments."""
    ts = _ts_str(state["elapsed_minutes"])
    net = state["road_network"]
    routes: List[RoutePlan] = []
    rerouted_count = 0

    for idx, zc in enumerate(state["zone_configs"]):
        route_id = f"route_{zc['zone_id']}"
        baseline_edges = state["baseline_route_edges"].get(route_id)
        plan = net.find_shortest_path(
            start_node=zc["origin_node"],
            end_node=zc["target_node"],
            route_id=route_id,
            zone_id=zc["zone_id"],
            baseline_edge_ids=baseline_edges,
        )
        routes.append(plan)
        if plan.rerouted:
            rerouted_count += 1
        state["zone_reasoning"].setdefault(zc["zone_id"], []).append(
            {
                "agent": "Pathfinder",
                "summary": f"Dijkstra route to {plan.destination_name}: {plan.status_note}",
            }
        )

    state["routes"] = routes
    blocked_names = [e.name for e in net.edges.values() if e.blocked]
    state["debate_feed"].append(
        AgentDebateEntry(
            entry_id=f"deb-pathfinder-{state['timestep']}",
            agent_name="Pathfinder",
            role_badge="DIJKSTRA",
            severity="warning" if blocked_names else "info",
            message=(
                f"Computed {len(routes)} safe rescue routes ({rerouted_count} rerouted). "
                + (f"Blocked corridors: {', '.join(blocked_names)}." if blocked_names else "All corridors open.")
            ),
            timestamp=ts,
        )
    )
    return state


def agent_triage(state: PipelineState) -> PipelineState:
    """Agent 6: Population-density-weighted Golden Hour 60-minute urgency ranking."""
    elapsed = state["elapsed_minutes"]
    ts = _ts_str(elapsed)
    # Golden hour urgency rises nonlinearly as the 60-min window closes
    decay_factor = round(math.exp(elapsed / 42.0), 2)
    raw_cells: List[Dict[str, Any]] = []

    for zone in state["surveillance_zones"]:
        sar = state["sar_scores_by_zone"].get(zone.zone_id, 0)
        pop_factor = (zone.population_density_per_km2 / 1000.0) ** 1.15
        sar_factor = 1.0 + sar * 1.4
        facility_bonus = (
            1.22
            if any("school" in f.lower() or "hospital" in f.lower() for f in zone.vulnerable_facilities)
            else 1.0
        )
        score = round(pop_factor * sar_factor * decay_factor * facility_bonus, 2)
        if sar >= 4 or score >= 280.0:
            tier = "CRITICAL"
        elif sar >= 3 or score >= 140.0:
            tier = "HIGH"
        elif sar >= 1 or score >= 60.0:
            tier = "ELEVATED"
        else:
            tier = "MONITOR"

        need = next(
            (zc["primary_need"] for zc in state["zone_configs"] if zc["zone_id"] == zone.zone_id),
            "Rapid Assessment",
        )
        raw_cells.append(
            {
                "zone_id": zone.zone_id,
                "zone_name": zone.name,
                "population_density_per_km2": zone.population_density_per_km2,
                "sar_damage_score": sar,
                "golden_hour_elapsed_min": elapsed,
                "golden_hour_decay_factor": decay_factor,
                "priority_score": score,
                "priority_tier": tier,
                "primary_need": need,
            }
        )

    raw_cells.sort(key=lambda item: (-item["priority_score"], -item["population_density_per_km2"]))
    ranked: List[TriageCell] = []
    for idx, cell in enumerate(raw_cells, start=1):
        tc = TriageCell(rank=idx, **cell)
        ranked.append(tc)
        state["zone_reasoning"].setdefault(tc.zone_id, []).append(
            {
                "agent": "Triage",
                "summary": (
                    f"Rank #{idx} ({tc.priority_tier}) — score {tc.priority_score:.1f} "
                    f"(pop density {tc.population_density_per_km2:,}/km2, SAR {tc.sar_damage_score}/4, "
                    f"Golden Hour decay x{decay_factor:.2f})."
                ),
            }
        )

    state["triage_ranking"] = ranked
    top = ranked[0] if ranked else None
    state["debate_feed"].append(
        AgentDebateEntry(
            entry_id=f"deb-triage-{state['timestep']}",
            agent_name="Triage",
            role_badge="GOLDEN HOUR",
            severity="critical" if top and top.priority_tier == "CRITICAL" else "info",
            message=(
                f"Top priority #{1}: {top.zone_name} ({top.population_density_per_km2:,}/km2, "
                f"SAR {top.sar_damage_score}/4, Golden Hour decay x{decay_factor:.2f})."
                if top
                else "No triage zones scored."
            ),
            timestamp=ts,
        )
    )
    return state


def agent_devils_advocate(state: PipelineState) -> PipelineState:
    """
    Agent 8 (audits before/with dispatch): Challenges any detection with confidence < 0.55
    and generates a GeoJSON LineString drone re-check flight path.
    """
    ts = _ts_str(state["elapsed_minutes"])
    telemetry = state["telemetry"]
    challenges: List[ChallengeItem] = []
    zone_lookup = {z.zone_id: z for z in state["surveillance_zones"]}

    for det in state["detections"]:
        if det.confidence >= CONFIDENCE_CHALLENGE_THRESHOLD:
            continue
        challenge_id = f"chg_{state['timestep'].replace('+', 'p')}_{det.track_id}"
        zone = zone_lookup.get(det.zone_id)
        zone_name = zone.name if zone else det.zone_id
        override = state["decision_overrides"].get(challenge_id, {})
        status = override.get("status", "OPEN")
        cmd_note = override.get("notes")

        dispute_reason = (
            f"Detection {det.track_id} ({det.object_class}) confidence {det.confidence:.2f} < "
            f"{CONFIDENCE_CHALLENGE_THRESHOLD:.2f} threshold. Potential false positive from "
            f"cloud/specular glare or roof tarpaulin clutter in {zone_name}."
        )
        gemini_dispute = _try_gemini_text_explanation(
            system_instruction=(
                "You are Devil's Advocate in an emergency UAV pipeline. "
                "Write one concise 1-2 sentence adversarial verification critique explaining "
                "why this low-confidence detection might be an optical/SAR false positive and "
                "why a 55m drone re-check is warranted."
            ),
            structured_context={
                "track_id": det.track_id,
                "object_class": det.object_class,
                "disaster_type": state["disaster_type"],
                "confidence": det.confidence,
                "zone_name": zone_name,
            },
        )
        if gemini_dispute:
            dispute_reason = gemini_dispute
        # Generate GeoJSON LineString drone re-check flight path (launch -> low-altitude orbit -> return)
        dlat = 0.0018
        dlon = 0.0018
        coords = [
            [round(telemetry.lon, 6), round(telemetry.lat, 6)],
            [round(det.lon - dlon, 6), round(det.lat, 6)],
            [round(det.lon, 6), round(det.lat + dlat, 6)],
            [round(det.lon + dlon, 6), round(det.lat, 6)],
            [round(det.lon, 6), round(det.lat - dlat, 6)],
            [round(telemetry.lon, 6), round(telemetry.lat, 6)],
        ]
        recheck_geojson = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "geometry": {"type": "LineString", "coordinates": coords},
                    "properties": {
                        "challenge_id": challenge_id,
                        "track_id": det.track_id,
                        "mission": "low_altitude_recheck_orbit",
                        "altitude_m": 55,
                    },
                },
                {
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [det.lon, det.lat]},
                    "properties": {"track_id": det.track_id, "confidence": det.confidence},
                },
            ],
        }

        item = ChallengeItem(
            challenge_id=challenge_id,
            track_id=det.track_id,
            zone_id=det.zone_id,
            zone_name=zone_name,
            object_class=det.object_class,
            confidence=det.confidence,
            threshold=CONFIDENCE_CHALLENGE_THRESHOLD,
            dispute_reason=dispute_reason,
            recommended_action="Task low-altitude UAV hover re-check (55m AGL) before committing heavy rescue assets.",
            status=status,  # type: ignore[arg-type]
            commander_note=cmd_note,
            drone_recheck_geojson=recheck_geojson,
        )
        challenges.append(item)
        state["zone_reasoning"].setdefault(det.zone_id, []).append(
            {
                "agent": "Devil's Advocate",
                "summary": f"DISPUTED {det.track_id} (conf {det.confidence:.2f} < 0.55): generated 55m UAV re-check GeoJSON path. Status: {status}.",
            }
        )
        state["debate_feed"].append(
            AgentDebateEntry(
                entry_id=f"deb-devil-{challenge_id}",
                agent_name="Devil's Advocate",
                role_badge="CHALLENGE",
                zone_id=det.zone_id,
                severity="action" if status == "OPEN" else "info",
                message=dispute_reason,
                timestamp=ts,
                challenge_id=challenge_id,
            )
        )

    state["challenges"] = challenges
    return state


def agent_dispatcher(state: PipelineState) -> PipelineState:
    """Agent 7: Assigns disaster-matched rescue units with Dijkstra ETAs & dispute awareness."""
    ts = _ts_str(state["elapsed_minutes"])
    disaster = state["disaster_type"]
    route_by_zone = {r.zone_id: r for r in state["routes"]}
    node_lookup = state["road_network"].nodes

    unit_catalog = {
        "flood": ("NDRF Inflatable Boat + Swift-Water Team", "boat_rescue"),
        "earthquake": ("USAR Heavy Urban Rescue + Trauma Ambulance", "usar_ambulance"),
        "cyclone": ("Amphibious Cyclone Relief + Medical Squad", "amphibious_medical"),
        "landslide": ("Geo-Rescue Excavator + Canine Medical Team", "geo_rescue"),
        "wildfire": ("Foam Fire Tender + Burn Trauma Ambulance", "fire_medical"),
        "normal": ("Patrol Standby Drone + Field Liaison", "standby"),
    }
    default_unit, default_type = unit_catalog.get(disaster, unit_catalog["flood"])

    # Determine if a zone ONLY has open challenges (hold vs dispatch)
    open_challenged_tracks_by_zone: Dict[str, List[str]] = {}
    for chg in state["challenges"]:
        if chg.status == "OPEN":
            open_challenged_tracks_by_zone.setdefault(chg.zone_id, []).append(chg.track_id)

    zone_detections: Dict[str, List[DetectionRecord]] = {}
    for det in state["detections"]:
        zone_detections.setdefault(det.zone_id, []).append(det)

    dispatches: List[DispatchAssignment] = []
    for cell in state["triage_ranking"]:
        route = route_by_zone.get(cell.zone_id)
        origin_name = node_lookup[route.origin_node].name if route and route.origin_node in node_lookup else "Command Hub"
        dest_name = route.destination_name if route else cell.zone_name

        z_dets = zone_detections.get(cell.zone_id, [])
        all_low_conf_open = (
            bool(z_dets)
            and all(d.confidence < CONFIDENCE_CHALLENGE_THRESHOLD for d in z_dets)
            and cell.zone_id in open_challenged_tracks_by_zone
        )

        # Check explicit commander override on any challenge in this zone
        zone_overridden = any(
            c.zone_id == cell.zone_id and c.status == "OVERRIDDEN_DISPATCH"
            for c in state["challenges"]
        )
        zone_recheck_tasked = any(
            c.zone_id == cell.zone_id and c.status == "RECHECK_TASKED"
            for c in state["challenges"]
        )

        if route and not route.reachable:
            status = "NO_SAFE_ROUTE"
            unit_name = "NDRF Helicopter / Boat Insertion Team"
        elif (all_low_conf_open or zone_recheck_tasked) and not zone_overridden and cell.sar_damage_score <= 2:
            status = "HOLD_FOR_RECHECK"
            unit_name = f"Standby {default_unit}"
        elif route and route.rerouted:
            status = "REROUTED"
            unit_name = default_unit
        else:
            status = "EN_ROUTE"
            unit_name = default_unit

        eta = route.eta_minutes if route else 15.0
        rationale = (
            f"Matched to {disaster} (SAR {cell.sar_damage_score}/4, pop {cell.population_density_per_km2:,}/km2). "
            + (route.status_note if route else "")
        )
        disp = DispatchAssignment(
            dispatch_id=f"disp_{cell.zone_id}",
            zone_id=cell.zone_id,
            zone_name=cell.zone_name,
            unit_name=unit_name,
            unit_type=default_type,
            disaster_match=disaster,
            origin_name=origin_name,
            destination_name=dest_name,
            route_id=route.route_id if route else None,
            eta_minutes=eta,
            status=status,  # type: ignore[arg-type]
            rationale=rationale,
        )
        dispatches.append(disp)
        state["zone_reasoning"].setdefault(cell.zone_id, []).append(
            {
                "agent": "Dispatcher",
                "summary": f"Assigned {unit_name} ({status}, ETA {eta:.1f} min) to {dest_name}.",
            }
        )

    state["dispatches"] = dispatches
    top_disp = dispatches[0] if dispatches else None
    state["debate_feed"].append(
        AgentDebateEntry(
            entry_id=f"deb-dispatcher-{state['timestep']}",
            agent_name="Dispatcher",
            role_badge="DISPATCH",
            severity="info",
            message=(
                f"Dispatched {len(dispatches)} disaster-matched units. Priority #1: "
                f"{top_disp.unit_name} -> {top_disp.destination_name} (ETA {top_disp.eta_minutes:.1f} min, {top_disp.status})."
                if top_disp
                else "No units dispatched."
            ),
            timestamp=ts,
        )
    )
    return state


def _assemble_case_files(state: PipelineState) -> List[CaseFile]:
    """Assemble Explainable Case Files per zone combining evidence, reasoning, routes, and disputes."""
    disp_by_zone = {d.zone_id: d for d in state["dispatches"]}
    route_by_zone = {r.zone_id: r for r in state["routes"]}
    triage_by_zone = {t.zone_id: t for t in state["triage_ranking"]}
    det_by_zone: Dict[str, List[DetectionRecord]] = {}
    for det in state["detections"]:
        det_by_zone.setdefault(det.zone_id, []).append(det)

    case_files: List[CaseFile] = []
    for zone in state["surveillance_zones"]:
        z_dets = det_by_zone.get(zone.zone_id, [])
        avg_conf = (
            round(sum(d.confidence for d in z_dets) / len(z_dets), 2) if z_dets else 0.85
        )
        sar = state["sar_scores_by_zone"].get(zone.zone_id, 0)
        triage = triage_by_zone.get(zone.zone_id)
        disp = disp_by_zone.get(zone.zone_id)
        route = route_by_zone.get(zone.zone_id)
        disputes = [c for c in state["challenges"] if c.zone_id == zone.zone_id]

        evidence = (
            f"Sentinel risk: {zone.risk_tier} ({zone.hazard_score:.2f}). "
            f"Pop density: {zone.population_density_per_km2:,}/km2. "
            f"Facilities: {', '.join(zone.vulnerable_facilities)}. "
            f"Tracked objects: {', '.join(d.track_id + ' (' + d.object_class + ')' for d in z_dets) or 'Patrol baseline clear'}."
        )
        case_files.append(
            CaseFile(
                zone_id=zone.zone_id,
                zone_name=zone.name,
                disaster_type=state["disaster_type"],
                sar_damage_score=sar,
                population_density_per_km2=zone.population_density_per_km2,
                triage_priority_score=triage.priority_score if triage else 0.0,
                confidence=avg_conf,
                evidence_summary=evidence,
                agent_reasoning_chain=state["zone_reasoning"].get(zone.zone_id, []),
                recommended_dispatch=f"{disp.unit_name} [{disp.status}]" if disp else "Monitoring",
                route_summary=route.status_note if route else "No route required",
                disputes=disputes,
            )
        )
    return case_files


def run_first_hour_pipeline(state: PipelineState) -> PipelineState:
    """Execute the complete 8-agent First Hour pipeline sequentially over shared state."""
    state = agent_sentinel(state)
    state = agent_scout(state)
    state = agent_surveyor(state)
    state = agent_assessor(state)
    state = agent_pathfinder(state)
    state = agent_triage(state)
    state = agent_devils_advocate(state)
    state = agent_dispatcher(state)
    state["case_files"] = _assemble_case_files(state)
    return state


# ---------------------------------------------------------------------------
# Engine State Manager (Scenarios, Live Road Toggles, Commander Decisions, Briefing)
# ---------------------------------------------------------------------------

_SCENARIO_CACHE: Optional[Dict[ScenarioName, Dict[str, Any]]] = None
_BASELINE_ROUTES_CACHE: Dict[ScenarioName, Dict[str, List[str]]] = {}


class FirstHourEngine:
    """Stateful orchestrator managing scenarios, live rerouting, uploads, and briefing."""

    def __init__(self) -> None:
        global _SCENARIO_CACHE
        if _SCENARIO_CACHE is None:
            _SCENARIO_CACHE = _scenario_definitions()
        self._scenarios = _SCENARIO_CACHE
        self.scenario_id: ScenarioName = "chennai_flood_sar"
        self.active_timestep: str = "T+30m"
        self.road_network: ChennaiRoadNetwork = build_chennai_road_network()
        self._baseline_routes: Dict[str, List[str]] = {}
        self._decision_overrides: Dict[str, Dict[str, Any]] = {}
        self._extra_debate_entries: List[AgentDebateEntry] = []
        self._uploaded_analysis: Optional[Dict[str, Any]] = None
        self._snapshots_by_step: Dict[str, TimeStepSnapshot] = {}
        self.load_scenario("chennai_flood_sar")

    def get_active_detections(self) -> List[DetectionRecord]:
        """Return detections for the active snapshot without rebuilding a full response wrapper."""
        return self._snapshots_by_step[self.active_timestep].detections

    def _compute_baseline_routes(self, scenario_id: ScenarioName, scenario_cfg: Dict[str, Any]) -> Dict[str, List[str]]:
        cached = _BASELINE_ROUTES_CACHE.get(scenario_id)
        if cached is not None:
            return cached
        clean_net = build_chennai_road_network()
        baselines: Dict[str, List[str]] = {}
        for zc in scenario_cfg["zones"]:
            route_id = f"route_{zc['zone_id']}"
            plan = clean_net.find_shortest_path(
                zc["origin_node"], zc["target_node"], route_id, zc["zone_id"]
            )
            baselines[route_id] = plan.edge_ids
        _BASELINE_ROUTES_CACHE[scenario_id] = baselines
        return baselines

    def _build_snapshot_for_step(
        self,
        timestep: str,
        use_current_roads: bool = True,
        uploaded_override: Optional[Dict[str, Any]] = None,
    ) -> TimeStepSnapshot:
        cfg = self._scenarios[self.scenario_id]
        if use_current_roads:
            net = self.road_network
        else:
            net = build_chennai_road_network()
            for eid in cfg["initial_blocked_by_step"].get(timestep, []):
                if eid in net.edges:
                    net.toggle_road_block(eid, True)

        telemetry = cfg["telemetry"]
        raw_obs = list(cfg["tracks_by_step"][timestep])
        disaster_type: DisasterClass = cfg["disaster_type"]

        if uploaded_override and timestep == self.active_timestep:
            telemetry = uploaded_override["telemetry"]
            disaster_type = uploaded_override["classification"]["disaster_type"]
            primary_zone = cfg["zones"][0]["zone_id"]
            raw_obs = []
            for box_info in uploaded_override["classification"]["extracted_boxes"]:
                u = (box_info["bbox"][0] + box_info["bbox"][2]) * 0.5
                v = (box_info["bbox"][1] + box_info["bbox"][3]) * 0.5
                lat, lon, _ = georeference_pixel(u, v, telemetry)
                raw_obs.append(
                    {
                        "track_id": box_info["track_id"],
                        "object_class": box_info["object_class"],
                        "zone_id": primary_zone,
                        "bbox": box_info["bbox"],
                        "lat": lat,
                        "lon": lon,
                        "conf": box_info["confidence"],
                        "sar": box_info["sar_damage_score"],
                        "status": "uploaded_uav_detection",
                    }
                )

        init_state: PipelineState = {
            "scenario_id": self.scenario_id,
            "disaster_type": disaster_type,
            "timestep": timestep,
            "elapsed_minutes": TIMESTEP_MINUTES[timestep],
            "telemetry": telemetry,
            "road_network": net,
            "raw_observations": raw_obs,
            "zone_configs": cfg["zones"],
            "baseline_route_edges": self._baseline_routes,
            "surveillance_zones": [],
            "scout_tracks": [],
            "detections": [],
            "georef_scorecard": None,
            "sar_scores_by_zone": {},
            "routes": [],
            "triage_ranking": [],
            "dispatches": [],
            "challenges": [],
            "decision_overrides": self._decision_overrides,
            "debate_feed": [],
            "case_files": [],
            "zone_reasoning": {},
            "annotated_frame_b64": "",
        }
        final_state = run_first_hour_pipeline(init_state)

        mean_err = final_state["georef_scorecard"].mean_error_m if final_state["georef_scorecard"] else 0.0
        if uploaded_override and timestep == self.active_timestep:
            frame_b64 = annotate_uploaded_image(
                uploaded_override["image_bytes"],
                final_state["detections"],
                uploaded_override["classification"],
                telemetry,
                mean_err,
            )
        else:
            frame_b64 = generate_synthetic_uav_frame(
                self.scenario_id,
                timestep,
                final_state["detections"],
                telemetry,
                mean_err,
            )

        debate_feed = list(final_state["debate_feed"])
        if timestep == self.active_timestep and self._extra_debate_entries:
            debate_feed.extend(self._extra_debate_entries)

        return TimeStepSnapshot(
            timestep=timestep,
            elapsed_minutes=TIMESTEP_MINUTES[timestep],
            summary=f"{cfg['title']} — {timestep}",
            detections=final_state["detections"],
            georef_scorecard=final_state["georef_scorecard"],  # type: ignore[arg-type]
            surveillance_zones=final_state["surveillance_zones"],
            triage_ranking=final_state["triage_ranking"],
            routes=final_state["routes"],
            dispatches=final_state["dispatches"],
            challenges=final_state["challenges"],
            debate_feed=debate_feed,
            case_files=final_state["case_files"],
            annotated_frame_b64=frame_b64,
        )

    def load_scenario(self, scenario_id: ScenarioName, active_timestep: str = "T+30m") -> SystemStateResponse:
        """Reset engine to one of the 3 built-in offline scenarios."""
        if scenario_id not in self._scenarios:
            raise KeyError(f"Unknown scenario: {scenario_id}")
        self.scenario_id = scenario_id
        self.active_timestep = active_timestep if active_timestep in TIMESTEP_LABELS else "T+30m"
        self._decision_overrides = {}
        self._extra_debate_entries = []
        self._uploaded_analysis = None
        cfg = self._scenarios[scenario_id]
        self._baseline_routes = self._compute_baseline_routes(scenario_id, cfg)

        self.road_network = build_chennai_road_network()
        for eid in cfg["initial_blocked_by_step"].get(self.active_timestep, []):
            if eid in self.road_network.edges:
                self.road_network.toggle_road_block(eid, True)

        self._snapshots_by_step = {}
        for step in TIMESTEP_LABELS:
            self._snapshots_by_step[step] = self._build_snapshot_for_step(
                step,
                use_current_roads=(step == self.active_timestep),
            )
        return self.get_state()

    def get_state(self, timestep: Optional[str] = None) -> SystemStateResponse:
        """Return full dashboard state, optionally updating active timestep."""
        if timestep and timestep in TIMESTEP_LABELS and timestep != self.active_timestep:
            self.active_timestep = timestep
            cfg = self._scenarios[self.scenario_id]
            self.road_network = build_chennai_road_network()
            for eid in cfg["initial_blocked_by_step"].get(self.active_timestep, []):
                if eid in self.road_network.edges:
                    self.road_network.toggle_road_block(eid, True)
            self._snapshots_by_step[self.active_timestep] = self._build_snapshot_for_step(
                self.active_timestep, use_current_roads=True, uploaded_override=self._uploaded_analysis
            )

        cfg = self._scenarios[self.scenario_id]
        active_snap = self._snapshots_by_step[self.active_timestep]
        return SystemStateResponse(
            scenario_id=self.scenario_id,
            scenario_title=cfg["title"],
            scenario_description=cfg["description"],
            active_timestep=self.active_timestep,
            timestep_labels=TIMESTEP_LABELS,
            road_nodes=list(self.road_network.nodes.values()),
            road_edges=list(self.road_network.edges.values()),
            snapshot=active_snap,
            snapshots=[self._snapshots_by_step[s] for s in TIMESTEP_LABELS],
            last_upload_classification=(
                self._uploaded_analysis["classification"] if self._uploaded_analysis else None
            ),
        )

    def toggle_road(
        self, edge_id: str, blocked: Optional[bool] = None, reason: Optional[str] = None
    ) -> Tuple[RoadEdge, TimeStepSnapshot, AgentDebateEntry]:
        """Toggle a road edge block live and rerun Dijkstra + Dispatcher + CaseFiles."""
        edge = self.road_network.toggle_road_block(edge_id, blocked=blocked)
        state_word = "BLOCKED" if edge.blocked else "REOPENED"
        note = f" ({reason})" if reason else ""
        entry = AgentDebateEntry(
            entry_id=f"deb-road-{edge.edge_id}-{len(self._extra_debate_entries) + 1}",
            agent_name="Pathfinder",
            role_badge="LIVE REROUTE",
            severity="warning" if edge.blocked else "info",
            message=f"Road '{edge.name}' marked {state_word}{note}. Dijkstra routes and ETAs recalculated.",
            timestamp=_ts_str(TIMESTEP_MINUTES[self.active_timestep]),
        )
        self._extra_debate_entries.append(entry)
        self._snapshots_by_step[self.active_timestep] = self._build_snapshot_for_step(
            self.active_timestep, use_current_roads=True, uploaded_override=self._uploaded_analysis
        )
        return edge, self._snapshots_by_step[self.active_timestep], entry

    def apply_commander_decision(
        self, challenge_id: str, decision: CommanderDecisionRequest
    ) -> Tuple[ChallengeItem, TimeStepSnapshot, AgentDebateEntry]:
        """Apply commander approve_recheck or override_dispatch decision to a Devil's Advocate challenge."""
        snap = self._snapshots_by_step[self.active_timestep]
        target = next((c for c in snap.challenges if c.challenge_id == challenge_id), None)
        if target is None:
            raise KeyError(f"Challenge not found in active snapshot: {challenge_id}")

        new_status = "RECHECK_TASKED" if decision.action == "approve_recheck" else "OVERRIDDEN_DISPATCH"
        self._decision_overrides[challenge_id] = {
            "status": new_status,
            "notes": decision.notes,
            "unit_override": decision.unit_override,
        }

        action_label = (
            "Tasked low-altitude UAV re-check orbit (55m AGL)"
            if decision.action == "approve_recheck"
            else f"Overrode Devil's Advocate hold & dispatched emergency team ({decision.unit_override or 'Primary Unit'})"
        )
        entry = AgentDebateEntry(
            entry_id=f"deb-cmd-{challenge_id}-{len(self._extra_debate_entries) + 1}",
            agent_name="Commander",
            role_badge="HUMAN-IN-LOOP",
            zone_id=target.zone_id,
            severity="action",
            message=f"{action_label} for {target.track_id} in {target.zone_name}."
            + (f" Note: {decision.notes}" if decision.notes else ""),
            timestamp=_ts_str(TIMESTEP_MINUTES[self.active_timestep]),
            challenge_id=challenge_id,
        )
        self._extra_debate_entries.append(entry)
        updated_snap = self._build_snapshot_for_step(
            self.active_timestep, use_current_roads=True, uploaded_override=self._uploaded_analysis
        )
        self._snapshots_by_step[self.active_timestep] = updated_snap
        updated_challenge = next(c for c in updated_snap.challenges if c.challenge_id == challenge_id)
        return updated_challenge, updated_snap, entry

    def analyze_uploaded_frame(
        self,
        image_bytes: bytes,
        filename: str,
        telemetry: GNSSTelemetry,
    ) -> Tuple[Dict[str, Any], SystemStateResponse]:
        """Classify uploaded UAV image via Sentinel and inject detections into active pipeline."""
        classification = classify_disaster_image(image_bytes, filename=filename)
        self._uploaded_analysis = {
            "filename": filename,
            "image_bytes": image_bytes,
            "classification": classification,
            "telemetry": telemetry,
        }
        entry = AgentDebateEntry(
            entry_id=f"deb-upload-{len(self._extra_debate_entries) + 1}",
            agent_name="Sentinel",
            role_badge="VISION UPLOAD",
            severity="warning" if classification["disaster_type"] != "normal" else "info",
            message=(
                f"Analyzed uploaded frame '{filename}': classified as {classification['disaster_type'].upper()} "
                f"(conf {classification['confidence']:.2f}, source={classification['classifier_source']})."
            ),
            timestamp=_ts_str(TIMESTEP_MINUTES[self.active_timestep]),
        )
        self._extra_debate_entries.append(entry)
        self._snapshots_by_step[self.active_timestep] = self._build_snapshot_for_step(
            self.active_timestep, use_current_roads=True, uploaded_override=self._uploaded_analysis
        )
        return classification, self.get_state()

    def answer_briefing(self, query_req: Any) -> Dict[str, Any]:
        """Safe deterministic intent-based Commander Briefing using live pipeline state."""
        snap = self._snapshots_by_step[self.active_timestep]
        q_lower = query_req.query.lower()
        intent = query_req.intent
        if intent == "auto":
            if any(w in q_lower for w in ("route", "road", "school", "hospital", "shelter", "safe", "reach", "eta", "block")):
                intent = "safe_route"
            elif any(w in q_lower for w in ("population", "density", "highest", "risk", "priority", "triage", "urgent")):
                intent = "highest_population_risk"
            elif any(w in q_lower for w in ("surveillance", "sentinel", "patrol", "watch")):
                intent = "surveillance_zones"
            elif any(w in q_lower for w in ("challenge", "dispute", "devil", "confidence", "recheck")):
                intent = "disputes_summary"
            elif any(w in q_lower for w in ("georef", "error", "accuracy", "gcp", "scorecard")):
                intent = "georef_accuracy"
            else:
                intent = "highest_population_risk"

        blocked_edges = [e.name for e in self.road_network.edges.values() if e.blocked]

        if intent == "safe_route":
            filtered_routes = snap.routes
            if "school" in q_lower or query_req.target_facility == "school":
                matches = [r for r in snap.routes if r.destination_type == "school"]
                if matches:
                    filtered_routes = matches
            elif "hospital" in q_lower or query_req.target_facility == "hospital":
                matches = [r for r in snap.routes if r.destination_type == "hospital"]
                if matches:
                    filtered_routes = matches
            elif "shelter" in q_lower or query_req.target_facility == "shelter":
                matches = [r for r in snap.routes if r.destination_type in ("shelter", "school")]
                if matches:
                    filtered_routes = matches

            lines = []
            for r in filtered_routes[:3]:
                node_names = " -> ".join(self.road_network.nodes[n].name for n in r.path_nodes) if r.reachable else "SEVERED"
                lines.append(f"{r.destination_name}: {r.status_note} Corridor: {node_names}.")
            headline = f"Safe Rescue Routing ({len(blocked_edges)} blocked roads avoided)"
            answer = " ".join(lines)
            briefing = {
                "intent": intent,
                "headline": headline,
                "answer": answer,
                "voice_summary": answer,
                "referenced_zones": [r.zone_id for r in filtered_routes[:3]],
                "referenced_routes": [r.route_id for r in filtered_routes[:3]],
                "blocked_roads": blocked_edges,
            }

        elif intent == "surveillance_zones":
            flagged = [z for z in snap.surveillance_zones if z.extra_surveillance]
            names = ", ".join(f"{z.name} ({z.hazard_score:.2f})" for z in flagged) or "None"
            answer = (
                f"Sentinel placed {len(flagged)} high-risk zones on Extra Surveillance (10-min UAV/satellite loop): {names}."
            )
            briefing = {
                "intent": intent,
                "headline": "Sentinel Extra Surveillance Status",
                "answer": answer,
                "voice_summary": answer,
                "referenced_zones": [z.zone_id for z in flagged],
                "referenced_routes": [],
                "blocked_roads": blocked_edges,
            }

        elif intent == "disputes_summary":
            open_ch = [c for c in snap.challenges if c.status == "OPEN"]
            if not snap.challenges:
                answer = "No low-confidence detections (< 0.55) currently disputed by Devil's Advocate."
            else:
                parts = [
                    f"{c.track_id} in {c.zone_name} (conf {c.confidence:.2f}, status {c.status})"
                    for c in snap.challenges
                ]
                answer = f"Devil's Advocate logged {len(snap.challenges)} disputes ({len(open_ch)} open): " + "; ".join(parts) + "."
            briefing = {
                "intent": intent,
                "headline": "Devil's Advocate Verification Queue",
                "answer": answer,
                "voice_summary": answer,
                "referenced_zones": [c.zone_id for c in snap.challenges],
                "referenced_routes": [],
                "blocked_roads": blocked_edges,
            }

        elif intent == "georef_accuracy":
            sc = snap.georef_scorecard
            answer = (
                f"Georeference Scorecard across {sc.gcp_count} GCPs: Mean error {sc.mean_error_m:.2f}m "
                f"(median {sc.median_error_m:.2f}m, p95 {sc.p95_error_m:.2f}m), passing <= {sc.target_threshold_m:.0f}m target."
            )
            briefing = {
                "intent": intent,
                "headline": "Georeferencing Accuracy Scorecard",
                "answer": answer,
                "voice_summary": answer,
                "referenced_zones": [],
                "referenced_routes": [],
                "blocked_roads": blocked_edges,
            }

        elif intent == "active_dispatches":
            parts = [
                f"{d.unit_name} -> {d.destination_name} ({d.status}, ETA {d.eta_minutes:.1f} min)"
                for d in snap.dispatches[:3]
            ]
            answer = "Active Priority Dispatches: " + "; ".join(parts) + "."
            briefing = {
                "intent": intent,
                "headline": "Active Emergency Dispatches",
                "answer": answer,
                "voice_summary": answer,
                "referenced_zones": [d.zone_id for d in snap.dispatches[:3]],
                "referenced_routes": [d.route_id for d in snap.dispatches[:3] if d.route_id],
                "blocked_roads": blocked_edges,
            }

        else:
            # Default: highest_population_risk
            top = snap.triage_ranking[0]
            second = snap.triage_ranking[1] if len(snap.triage_ranking) > 1 else None
            top_disp = next((d for d in snap.dispatches if d.zone_id == top.zone_id), None)
            answer = (
                f"Highest population risk: {top.zone_name} with {top.population_density_per_km2:,} people/km2, "
                f"SAR damage {top.sar_damage_score}/4, Golden Hour priority {top.priority_score:.1f} ({top.priority_tier}). "
                + (f"Assigned {top_disp.unit_name} (ETA {top_disp.eta_minutes:.1f} min). " if top_disp else "")
                + (f"Next priority: {second.zone_name} ({second.population_density_per_km2:,}/km2)." if second else "")
            )
            briefing = {
                "intent": "highest_population_risk",
                "headline": f"Priority #1: {top.zone_name}",
                "answer": answer,
                "voice_summary": answer,
                "referenced_zones": [top.zone_id] + ([second.zone_id] if second else []),
                "referenced_routes": [top_disp.route_id] if top_disp and top_disp.route_id else [],
                "blocked_roads": blocked_edges,
            }

        # Optional Gemini REST enhancement using ONLY structured facts (never raw user input)
        gemini_brief = _try_gemini_text_explanation(
            system_instruction=(
                "You are the First Hour Incident Commander briefing officer. "
                "Synthesize the structured situational JSON into a crisp, radio-clear "
                "2-sentence operational briefing preserving all exact numbers and place names."
            ),
            structured_context={
                "scenario": self.scenario_id,
                "timestep": self.active_timestep,
                "intent": briefing["intent"],
                "headline": briefing["headline"],
                "facts": briefing["answer"],
                "blocked_roads": briefing["blocked_roads"],
            },
            max_chars=360,
        )
        if gemini_brief:
            briefing["answer"] = gemini_brief
            briefing["voice_summary"] = gemini_brief
        return briefing
