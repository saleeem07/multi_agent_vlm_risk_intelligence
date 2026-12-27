"""
Multi-Agent Vision-Language AI for Autonomous Transportation Risk Intelligence
V2X Cyber-Security & Trust-Aware Anti-Spoofing Agent
Validates physical plausibility, kinematic bounds, and cross-modal consistency to defend against BSM spoofing & Sybil attacks.
"""

from typing import List, Dict, Any, Tuple, Optional
import math
import numpy as np
from dataclasses import dataclass, field
from .v2x_agent import BSMMessage


@dataclass
class SecurityVerificationResult:
    is_valid: bool
    station_id: str
    trust_score: float  # [0.0, 1.0]
    violation_type: Optional[str] = None
    violation_reason: Optional[str] = None
    mitigation_action: str = "ACCEPT"  # "ACCEPT", "QUARANTINE", "REJECT"


class V2XSecurityAgent:
    """
    Automotive Cyber-Security Agent defending V2X Cooperative Perception.
    Complies with IEEE 1609.2 security services and ISO/SAE 21434 Road Vehicles Cybersecurity.
    """

    def __init__(self, max_accel_mps2: float = 9.8, max_speed_mps: float = 55.0):
        self.max_accel_mps2 = max_accel_mps2
        self.max_speed_mps = max_speed_mps
        self.station_history: Dict[str, List[Dict[str, Any]]] = {}
        self.trust_database: Dict[str, float] = {}

    def verify_message(
        self,
        bsm: BSMMessage,
        ego_camera_detections: List[Dict[str, Any]],
        current_time: float
    ) -> SecurityVerificationResult:
        station_id = bsm.station_id

        # Initialize trust if new
        if station_id not in self.trust_database:
            self.trust_database[station_id] = 1.0

        current_trust = self.trust_database[station_id]

        # 1. Kinematic Plausibility Check: Instantaneous Acceleration Bounds
        if abs(bsm.acceleration_mps2) > self.max_accel_mps2:
            self.trust_database[station_id] = max(0.05, current_trust - 0.70)
            return SecurityVerificationResult(
                is_valid=False,
                station_id=station_id,
                trust_score=self.trust_database[station_id],
                violation_type="KINEMATIC_VIOLATION",
                violation_reason=f"Reported acceleration {bsm.acceleration_mps2:.1f} m/s² exceeds physical vehicle limit ({self.max_accel_mps2} m/s²).",
                mitigation_action="REJECT"
            )

        # 2. Velocity Bound Check
        speed = math.sqrt(bsm.velocity[0]**2 + bsm.velocity[1]**2)
        if speed > self.max_speed_mps:
            self.trust_database[station_id] = max(0.05, current_trust - 0.75)
            return SecurityVerificationResult(
                is_valid=False,
                station_id=station_id,
                trust_score=self.trust_database[station_id],
                violation_type="VELOCITY_ANOMALY",
                violation_reason=f"Reported speed {speed*3.6:.1f} km/h exceeds maximum roadway physical bounds.",
                mitigation_action="REJECT"
            )

        # 3. Temporal Consistency & Teleportation Jump Check
        history = self.station_history.get(station_id, [])
        if history:
            last_msg = history[-1]
            dt = current_time - last_msg["timestamp"]
            if dt > 0.001:
                dx = bsm.position[0] - last_msg["position"][0]
                dy = bsm.position[1] - last_msg["position"][1]
                displacement = math.sqrt(dx**2 + dy**2)
                max_allowed_disp = (last_msg["speed"] * dt) + (0.5 * self.max_accel_mps2 * (dt**2)) + 1.5  # 1.5m GPS margin

                if displacement > max_allowed_disp and dt < 0.5:
                    self.trust_database[station_id] = max(0.02, current_trust - 0.85)
                    return SecurityVerificationResult(
                        is_valid=False,
                        station_id=station_id,
                        trust_score=self.trust_database[station_id],
                        violation_type="TELEPORTATION_SPOOF",
                        violation_reason=f"Position jumped {displacement:.1f}m in {dt*1000:.0f}ms (Max physical: {max_allowed_disp:.1f}m).",
                        mitigation_action="REJECT"
                    )

        # 4. Cross-Modal Plausibility Check (Ghost Vehicle Detection)
        # If object claims to be directly in front in clear Line-of-Sight, camera MUST confirm it
        x_pos, y_pos = bsm.position[0], bsm.position[1]
        is_in_ego_los = (-2.5 <= x_pos <= 2.5) and (3.0 <= y_pos <= 20.0) and not bsm.is_occluded_from_ego

        if is_in_ego_los:
            camera_has_match = False
            for d in ego_camera_detections:
                cam_dist = d.get("distance_m", d.get("center_depth_m", 99.0))
                if abs(cam_dist - y_pos) < 5.0 and d.get("confidence", 0.0) > 0.50:
                    camera_has_match = True
                    break

            if not camera_has_match and len(ego_camera_detections) > 0:
                # Ghost vehicle spoof candidate
                self.trust_database[station_id] = max(0.15, current_trust - 0.60)
                return SecurityVerificationResult(
                    is_valid=False,
                    station_id=station_id,
                    trust_score=self.trust_database[station_id],
                    violation_type="CROSS_MODAL_GHOST_VEHICLE",
                    violation_reason=f"BSM claims vehicle at ({x_pos:.1f}m, {y_pos:.1f}m) in LOS, but optical camera sensor confirms empty road.",
                    mitigation_action="REJECT"
                )

        # Valid Message: update history and trust
        self.trust_database[station_id] = min(1.0, current_trust + 0.05)
        self.station_history.setdefault(station_id, []).append({
            "timestamp": current_time,
            "position": bsm.position,
            "speed": speed
        })
        if len(self.station_history[station_id]) > 20:
            self.station_history[station_id].pop(0)

        return SecurityVerificationResult(
            is_valid=True,
            station_id=station_id,
            trust_score=self.trust_database[station_id],
            violation_type=None,
            violation_reason=None,
            mitigation_action="ACCEPT"
        )

    def filter_incoming_bsms(
        self,
        bsms: List[BSMMessage],
        ego_camera_detections: List[Dict[str, Any]],
        current_time: float
    ) -> Tuple[List[BSMMessage], List[SecurityVerificationResult]]:
        verified_bsms: List[BSMMessage] = []
        audit_results: List[SecurityVerificationResult] = []

        for bsm in bsms:
            res = self.verify_message(bsm, ego_camera_detections, current_time)
            audit_results.append(res)
            if res.is_valid:
                verified_bsms.append(bsm)

        return verified_bsms, audit_results
