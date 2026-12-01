"""Pydantic v2 schemas and strict input validation for First Hour Disaster Response."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ALLOWED_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png"})
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB strict cap

DisasterClass = Literal["flood", "earthquake", "cyclone", "landslide", "wildfire", "normal"]
ScenarioName = Literal["chennai_flood_sar", "earthquake_collapse", "coastal_cyclone"]
CommanderAction = Literal["approve_recheck", "override_dispatch"]
BriefingIntent = Literal[
    "auto",
    "safe_route",
    "highest_population_risk",
    "surveillance_zones",
    "active_dispatches",
    "disputes_summary",
    "georef_accuracy",
]

_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_INJECTION_PATTERNS = re.compile(
    r"(?i)(ignore\s+(all\s+)?(previous|prior|above)\s+instructions?"
    r"|disregard\s+(the\s+)?(system|previous)"
    r"|system\s+prompt"
    r"|developer\s+(mode|message)"
    r"|jailbreak"
    r"|dan\s+mode"
    r"|reveal\s+(your\s+)?(prompt|instructions|secrets|env)"
    r"|<\s*script"
    r"|javascript\s*:"
    r"|\{\{.*?\}\}"
    r"|\$\{.*?\}"
    r"|__import__"
    r"|eval\s*\("
    r"|exec\s*\()"
)
_UNSAFE_HTML_RE = re.compile(r"[<>`]")


def validate_safe_identifier(value: str, field_name: str = "identifier") -> str:
    """Validate path/resource IDs strictly against safe ASCII characters."""
    cleaned = value.strip()
    if not _SAFE_ID_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid {field_name}: must match ^[a-zA-Z0-9_-]{{1,64}}$")
    return cleaned


def sanitize_safe_text(value: Optional[str], max_len: int = 240) -> Optional[str]:
    """Strip control characters and reject HTML/script delimiters."""
    if value is None:
        return None
    cleaned = _CONTROL_CHAR_RE.sub("", value).strip()
    if not cleaned:
        return None
    if len(cleaned) > max_len:
        raise ValueError(f"Text exceeds maximum length of {max_len} characters")
    if _UNSAFE_HTML_RE.search(cleaned):
        raise ValueError("Unsupported markup characters are not allowed")
    return cleaned


def sanitize_upload_filename(filename: Optional[str]) -> str:
    """Return a safe, traversal-free filename or raise ValueError."""
    if not filename or _CONTROL_CHAR_RE.search(filename):
        raise ValueError("Missing or invalid upload filename")
    # Take only final path segment across POSIX and Windows separators
    basename = filename.replace("\\", "/").split("/")[-1].strip()
    if not basename or basename.startswith(".") or ".." in basename:
        raise ValueError("Invalid filename")
    dot_idx = basename.rfind(".")
    if dot_idx <= 0:
        raise ValueError("File extension is required (.jpg, .jpeg, .png)")
    ext = basename[dot_idx:].lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise ValueError("Unsupported file format; only .jpg, .jpeg, and .png are allowed")
    stem = re.sub(r"[^a-zA-Z0-9_-]", "_", basename[:dot_idx])[:48].strip("_") or "uav_frame"
    return f"{stem}{ext}"


class GNSSTelemetry(BaseModel):
    """Strict UAV GNSS + gimbal attitude + camera intrinsic telemetry."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    lat: float = Field(default=13.0067, ge=-90.0, le=90.0)
    lon: float = Field(default=80.2206, ge=-180.0, le=180.0)
    altitude_m: float = Field(default=120.0, gt=5.0, le=5000.0)
    ground_elevation_m: float = Field(default=0.0, ge=-100.0, le=4000.0)
    yaw_deg: float = Field(default=0.0, ge=-360.0, le=360.0)
    pitch_deg: float = Field(default=-90.0, ge=-90.0, le=-15.0)
    roll_deg: float = Field(default=0.0, ge=-45.0, le=45.0)
    focal_length_px: float = Field(default=820.0, gt=50.0, le=10000.0)
    sensor_width_px: int = Field(default=1280, ge=64, le=8192)
    sensor_height_px: int = Field(default=720, ge=64, le=8192)
    k1: float = Field(default=-0.04, ge=-1.0, le=1.0)
    k2: float = Field(default=0.01, ge=-1.0, le=1.0)
    gnss_hdop_m: float = Field(default=2.1, ge=0.3, le=50.0)
    attitude_sigma_deg: float = Field(default=0.55, ge=0.05, le=10.0)

    @model_validator(mode="after")
    def _validate_agl_clearance(self) -> "GNSSTelemetry":
        if self.altitude_m <= self.ground_elevation_m + 5.0:
            raise ValueError("UAV altitude_m must be at least 5m above ground_elevation_m")
        return self


class RoadToggleRequest(BaseModel):
    """Request body for blocking or unblocking a road segment."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    blocked: Optional[bool] = None
    reason: Optional[str] = Field(default=None, max_length=120)

    @field_validator("reason")
    @classmethod
    def _clean_reason(cls, v: Optional[str]) -> Optional[str]:
        return sanitize_safe_text(v, max_len=120)


class CommanderDecisionRequest(BaseModel):
    """Commander human-in-the-loop action for Devil's Advocate challenges."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    action: CommanderAction
    notes: Optional[str] = Field(default=None, max_length=240)
    unit_override: Optional[str] = Field(default=None, max_length=80)

    @field_validator("notes")
    @classmethod
    def _clean_notes(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        if _INJECTION_PATTERNS.search(v):
            raise ValueError("Disallowed instruction pattern in commander notes")
        return sanitize_safe_text(v, max_len=240)

    @field_validator("unit_override")
    @classmethod
    def _clean_unit(cls, v: Optional[str]) -> Optional[str]:
        return sanitize_safe_text(v, max_len=80)


class BriefingQueryRequest(BaseModel):
    """Structured commander briefing query with prompt-injection guards."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(..., min_length=2, max_length=240)
    intent: BriefingIntent = "auto"
    target_facility: Literal["school", "hospital", "shelter", "any"] = "any"

    @field_validator("query")
    @classmethod
    def _guard_prompt_injection(cls, v: str) -> str:
        cleaned = _CONTROL_CHAR_RE.sub("", v).strip()
        if len(cleaned) < 2:
            raise ValueError("Briefing query is too short")
        if _UNSAFE_HTML_RE.search(cleaned):
            raise ValueError("Unsupported markup characters in briefing query")
        if _INJECTION_PATTERNS.search(cleaned):
            raise ValueError("Query rejected by prompt-injection safety filter")
        return cleaned


class DetectionRecord(BaseModel):
    """Tracked and georeferenced object detection."""

    track_id: str
    object_class: str
    disaster_type: DisasterClass
    bbox: List[int] = Field(..., min_length=4, max_length=4)
    lat: float
    lon: float
    error_radius_m: float
    confidence: float = Field(..., ge=0.0, le=1.0)
    timestamp: str
    zone_id: str
    sar_damage_score: int = Field(default=0, ge=0, le=4)
    status_label: str = "active"


class GeorefGCPResult(BaseModel):
    """Single Ground Control Point accuracy measurement."""

    gcp_id: str
    label: str
    true_lat: float
    true_lon: float
    est_lat: float
    est_lon: float
    error_m: float


class GeorefScorecard(BaseModel):
    """Georeferencing validation metrics against GCPs."""

    gcp_count: int
    mean_error_m: float
    median_error_m: float
    p95_error_m: float
    min_error_m: float
    max_error_m: float
    std_error_m: float
    target_threshold_m: float = 10.0
    passes_target: bool
    distribution_bins: Dict[str, int]
    gcp_results: List[GeorefGCPResult]


class RoadNode(BaseModel):
    """Intersection, hospital, school/shelter, or dispatch depot on Chennai road graph."""

    node_id: str
    name: str
    node_type: Literal["hub", "hospital", "school", "shelter", "junction"]
    lat: float
    lon: float


class RoadEdge(BaseModel):
    """Road graph edge with live block status."""

    edge_id: str
    name: str
    from_node: str
    to_node: str
    distance_km: float
    base_speed_kmh: float
    travel_time_min: float
    blocked: bool = False
    flood_depth_m: float = 0.0
    road_type: str = "arterial"
    coordinates: List[List[float]]


class RoutePlan(BaseModel):
    """Computed Dijkstra rescue route."""

    route_id: str
    origin_node: str
    destination_node: str
    destination_name: str
    destination_type: str
    zone_id: str
    reachable: bool
    rerouted: bool = False
    path_nodes: List[str]
    edge_ids: List[str]
    coordinates: List[List[float]]
    total_distance_km: float
    eta_minutes: float
    status_note: str


class SurveillanceZone(BaseModel):
    """Sentinel hazard zone with surveillance level and population metadata."""

    zone_id: str
    name: str
    center_lat: float
    center_lon: float
    radius_m: float
    hazard_score: float = Field(..., ge=0.0, le=1.0)
    risk_tier: Literal["Low", "Medium", "High"]
    extra_surveillance: bool
    patrol_interval_min: int
    population_density_per_km2: int
    estimated_population: int
    vulnerable_facilities: List[str]
    sentinel_drivers: List[str]


class TriageCell(BaseModel):
    """Golden-hour population-density-weighted priority ranking cell."""

    rank: int
    zone_id: str
    zone_name: str
    population_density_per_km2: int
    sar_damage_score: int = Field(..., ge=0, le=4)
    golden_hour_elapsed_min: int
    golden_hour_decay_factor: float
    priority_score: float
    priority_tier: Literal["CRITICAL", "HIGH", "ELEVATED", "MONITOR"]
    primary_need: str


class DispatchAssignment(BaseModel):
    """Disaster-matched emergency response unit dispatch."""

    dispatch_id: str
    zone_id: str
    zone_name: str
    unit_name: str
    unit_type: str
    disaster_match: str
    origin_name: str
    destination_name: str
    route_id: Optional[str] = None
    eta_minutes: float
    status: Literal["EN_ROUTE", "HOLD_FOR_RECHECK", "REROUTED", "NO_SAFE_ROUTE"]
    rationale: str


class ChallengeItem(BaseModel):
    """Devil's Advocate low-confidence dispute + drone re-check GeoJSON path."""

    challenge_id: str
    track_id: str
    zone_id: str
    zone_name: str
    object_class: str
    confidence: float
    threshold: float = 0.55
    dispute_reason: str
    recommended_action: str
    status: Literal["OPEN", "RECHECK_TASKED", "OVERRIDDEN_DISPATCH"]
    commander_note: Optional[str] = None
    drone_recheck_geojson: Dict[str, Any]


class AgentDebateEntry(BaseModel):
    """Structured message in the live multi-agent debate feed."""

    entry_id: str
    agent_name: str
    role_badge: str
    zone_id: Optional[str] = None
    severity: Literal["info", "warning", "critical", "action"]
    message: str
    timestamp: str
    challenge_id: Optional[str] = None


class CaseFile(BaseModel):
    """Explainable per-zone case file for commander audit."""

    zone_id: str
    zone_name: str
    disaster_type: DisasterClass
    sar_damage_score: int = Field(..., ge=0, le=4)
    population_density_per_km2: int
    triage_priority_score: float
    confidence: float
    evidence_summary: str
    agent_reasoning_chain: List[Dict[str, str]]
    recommended_dispatch: str
    route_summary: str
    disputes: List[ChallengeItem]


class TimeStepSnapshot(BaseModel):
    """Complete pipeline snapshot for one temporal frame."""

    timestep: str
    elapsed_minutes: int
    summary: str
    detections: List[DetectionRecord]
    georef_scorecard: GeorefScorecard
    surveillance_zones: List[SurveillanceZone]
    triage_ranking: List[TriageCell]
    routes: List[RoutePlan]
    dispatches: List[DispatchAssignment]
    challenges: List[ChallengeItem]
    debate_feed: List[AgentDebateEntry]
    case_files: List[CaseFile]
    annotated_frame_b64: str


class SystemStateResponse(BaseModel):
    """Full dashboard state payload."""

    scenario_id: ScenarioName
    scenario_title: str
    scenario_description: str
    active_timestep: str
    timestep_labels: List[str]
    road_nodes: List[RoadNode]
    road_edges: List[RoadEdge]
    snapshot: TimeStepSnapshot
    snapshots: List[TimeStepSnapshot]
    last_upload_classification: Optional[Dict[str, Any]] = None


class RoadToggleResponse(BaseModel):
    """Response after blocking/unblocking a road edge."""

    edge: RoadEdge
    road_edges: List[RoadEdge]
    routes: List[RoutePlan]
    dispatches: List[DispatchAssignment]
    case_files: List[CaseFile]
    debate_entry: AgentDebateEntry


class DecisionResponse(BaseModel):
    """Response after commander resolves a Devil's Advocate challenge."""

    challenge: ChallengeItem
    dispatches: List[DispatchAssignment]
    case_files: List[CaseFile]
    debate_entry: AgentDebateEntry


class BriefingResponse(BaseModel):
    """Safe intent-based commander briefing answer."""

    intent: str
    headline: str
    answer: str
    voice_summary: str
    referenced_zones: List[str]
    referenced_routes: List[str]
    blocked_roads: List[str]


class AnalyzeResponse(BaseModel):
    """Response after uploading and analyzing a UAV/satellite image."""

    filename: str
    classification: Dict[str, Any]
    state: SystemStateResponse
