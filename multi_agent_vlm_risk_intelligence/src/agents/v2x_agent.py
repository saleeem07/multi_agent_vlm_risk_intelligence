"""
Multi-Agent Vision-Language AI for Autonomous Transportation Risk Intelligence
V2X Communication Agent: Cooperative BSM/SPaT Ingestion + Weighted Kalman Filter State Fusion
"""

from typing import List, Dict, Any, Tuple, Optional
import math
import numpy as np
from dataclasses import dataclass, field


@dataclass
class BSMMessage:
    """Basic Safety Message (BSM) broadcasted over V2X (DSRC / C-V2X)."""
    station_id: str
    timestamp: float
    position: List[float]  # [x, y] in meters relative to ego or UTM
    velocity: List[float]  # [vx, vy] in m/s
    heading_deg: float
    acceleration_mps2: float
    vehicle_type: str  # "car", "bus", "truck", "motorcycle", "rsu_detection"
    is_occluded_from_ego: bool = False
    perceived_hazards: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "station_id": self.station_id,
            "timestamp": self.timestamp,
            "position": self.position,
            "velocity": self.velocity,
            "heading_deg": self.heading_deg,
            "acceleration_mps2": self.acceleration_mps2,
            "vehicle_type": self.vehicle_type,
            "is_occluded_from_ego": self.is_occluded_from_ego,
            "perceived_hazards": self.perceived_hazards,
        }


@dataclass
class SPaTMessage:
    """Signal Phase and Timing (SPaT) message from Roadside Units (RSU)."""
    intersection_id: str
    timestamp: float
    active_phase: str  # "green", "yellow", "red"
    time_to_change_s: float
    crosswalk_occupied: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "intersection_id": self.intersection_id,
            "timestamp": self.timestamp,
            "active_phase": self.active_phase,
            "time_to_change_s": self.time_to_change_s,
            "crosswalk_occupied": self.crosswalk_occupied,
        }


@dataclass
class TrackedObjectState:
    object_id: str
    class_name: str
    state_vector: np.ndarray  # [x, y, vx, vy]^T
    covariance: np.ndarray    # 4x4 matrix
    last_update_time: float
    is_occluded: bool = False
    occluded_by: Optional[str] = None
    rsu_detected: bool = False
    source: str = "v2x"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "object_id": self.object_id,
            "class_name": self.class_name,
            "position": [float(self.state_vector[0]), float(self.state_vector[1])],
            "velocity": [float(self.state_vector[2]), float(self.state_vector[3])],
            "speed_mps": float(math.sqrt(self.state_vector[2]**2 + self.state_vector[3]**2)),
            "is_occluded": self.is_occluded,
            "occluded_by": self.occluded_by,
            "rsu_detected": self.rsu_detected,
            "source": self.source,
        }


class V2XCommunicationAgent:
    """
    Ingests BSM and SPaT streams at 10 Hz.
    Maintains a cooperative multi-target Kalman filter state estimate:
    x_hat_t = x_hat_t_minus + K_t * (z_t - H * x_hat_t_minus)  (Eq. 1)
    """

    def __init__(self, agent_id: str = "v2x_agent_0", dt: float = 0.1):
        self.agent_id = agent_id
        self.dt = dt
        self.latency_ms = 4.0  # Measured 4 ms (Table V)
        self.memory_mb = 22.0
        
        # State transition matrix F for constant velocity model: [x, y, vx, vy]
        self.F = np.array([
            [1.0, 0.0, dt,  0.0],
            [0.0, 1.0, 0.0, dt ],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0]
        ], dtype=np.float32)
        
        # Measurement matrix H mapping state to [x, y] position observations
        self.H = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0]
        ], dtype=np.float32)
        
        # Process noise covariance Q
        q_pos = 0.05
        q_vel = 0.2
        self.Q = np.diag([q_pos, q_pos, q_vel, q_vel]).astype(np.float32)
        
        # Measurement noise covariance R
        self.R = np.diag([0.5, 0.5]).astype(np.float32)
        
        self.tracked_objects: Dict[str, TrackedObjectState] = {}
        self.latest_spat: Optional[SPaTMessage] = None

    def predict(self):
        """Kalman filter prediction step for all active tracks."""
        for obj_id, track in list(self.tracked_objects.items()):
            # Predict state
            track.state_vector = self.F @ track.state_vector
            # Predict covariance
            track.covariance = self.F @ track.covariance @ self.F.T + self.Q

    def update_with_bsm(self, bsm: BSMMessage):
        """
        Kalman filter measurement update (Eq. 1 in paper) using incoming BSM.
        """
        obj_id = bsm.station_id
        z = np.array([bsm.position[0], bsm.position[1]], dtype=np.float32)
        
        if obj_id not in self.tracked_objects:
            # Initialize new track
            init_state = np.array([bsm.position[0], bsm.position[1], bsm.velocity[0], bsm.velocity[1]], dtype=np.float32)
            init_cov = np.eye(4, dtype=np.float32) * 1.0
            self.tracked_objects[obj_id] = TrackedObjectState(
                object_id=obj_id,
                class_name=bsm.vehicle_type,
                state_vector=init_state,
                covariance=init_cov,
                last_update_time=bsm.timestamp,
                is_occluded=bsm.is_occluded_from_ego,
                occluded_by="bus_0" if bsm.is_occluded_from_ego else None,
                rsu_detected=(bsm.vehicle_type == "rsu_detection"),
                source="rsu_v2x" if bsm.vehicle_type == "rsu_detection" else "v2x_bsm"
            )
            return

        track = self.tracked_objects[obj_id]
        
        # Innovation y = z - H * x_minus
        y = z - (self.H @ track.state_vector)
        
        # Innovation covariance S = H * P * H^T + R
        S = self.H @ track.covariance @ self.H.T + self.R
        
        # Kalman Gain K = P * H^T * S^-1
        K = track.covariance @ self.H.T @ np.linalg.inv(S)
        
        # Updated state x = x_minus + K * y
        track.state_vector = track.state_vector + (K @ y)
        
        # Updated covariance P = (I - K * H) * P
        I = np.eye(4, dtype=np.float32)
        track.covariance = (I - K @ self.H) @ track.covariance
        
        track.last_update_time = bsm.timestamp
        track.is_occluded = bsm.is_occluded_from_ego
        if bsm.is_occluded_from_ego and not track.occluded_by:
            track.occluded_by = "bus_0"

    def process_cycle(self, incoming_bsms: List[BSMMessage], incoming_spat: Optional[SPaTMessage] = None) -> Dict[str, Dict[str, Any]]:
        """Run 1 cycle: predict, update with all incoming BSM packets, return cooperative track state dictionary."""
        self.predict()
        
        for bsm in incoming_bsms:
            self.update_with_bsm(bsm)
            
        if incoming_spat:
            self.latest_spat = incoming_spat

        return {k: v.to_dict() for k, v in self.tracked_objects.items()}

    def publish_to_bus(self, bus, tracks: Dict[str, Dict[str, Any]]):
        """Publish cooperative track estimates to the shared belief state bus."""
        payload = {
            "v2x_tracks": tracks,
            "spat": self.latest_spat.to_dict() if self.latest_spat else None,
            "num_v2x_targets": len(tracks),
            "latency_ms": self.latency_ms,
            "memory_mb": self.memory_mb
        }
        bus.publish(self.agent_id, "v2x", payload)
