"""
Multi-Agent Vision-Language AI for Autonomous Transportation Risk Intelligence
Shared Multi-Agent Message Bus (Belief State Broker)
"""

from typing import Dict, Any, List, Optional, Callable
import time
import copy
from dataclasses import dataclass, field


@dataclass
class AgentMessage:
    agent_id: str
    topic: str
    timestamp: float
    cycle_idx: int
    data: Dict[str, Any]


@dataclass
class BeliefStateSnapshot:
    cycle_idx: int
    timestamp: float
    camera_frame_idx: int = 0
    detections: List[Dict[str, Any]] = field(default_factory=list)
    scene_caption: str = ""
    scene_graph: Dict[str, Any] = field(default_factory=dict)
    v2x_tracks: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    fused_state: Dict[str, Any] = field(default_factory=dict)
    ego_speed_mps: float = 12.0
    road_type: str = "urban_intersection"
    risk_scores: Dict[str, float] = field(default_factory=dict)
    active_hazards: List[Dict[str, Any]] = field(default_factory=list)
    alerts: List[Dict[str, Any]] = field(default_factory=list)


class SharedBeliefStateBus:
    """
    Asynchronous publish-subscribe message bus maintaining a shared belief state.
    Operates at a 10 Hz cycle decoupled from individual agent processing times
    to prevent head-of-line blocking.
    """

    def __init__(self, cycle_freq_hz: float = 10.0):
        self.cycle_freq_hz = cycle_freq_hz
        self.cycle_interval_s = 1.0 / cycle_freq_hz
        self.current_cycle: int = 0
        self.current_time: float = time.time()
        
        self._belief_state = BeliefStateSnapshot(cycle_idx=0, timestamp=self.current_time)
        self._subscribers: Dict[str, List[Callable[[AgentMessage], None]]] = {}
        self._message_history: List[AgentMessage] = []

    def subscribe(self, topic: str, callback: Callable[[AgentMessage], None]):
        """Subscribe a handler to a specific bus topic."""
        if topic not in self._subscribers:
            self._subscribers[topic] = []
        self._subscribers[topic].append(callback)

    def publish(self, agent_id: str, topic: str, data: Dict[str, Any]):
        """Publish a message from an agent onto the bus and update the belief state."""
        msg = AgentMessage(
            agent_id=agent_id,
            topic=topic,
            timestamp=time.time(),
            cycle_idx=self.current_cycle,
            data=copy.deepcopy(data)
        )
        self._message_history.append(msg)
        self._update_belief_state(topic, data)
        
        if topic in self._subscribers:
            for cb in self._subscribers[topic]:
                try:
                    cb(msg)
                except Exception as e:
                    print(f"Error in subscriber callback for {topic}: {e}")

    def _update_belief_state(self, topic: str, data: Dict[str, Any]):
        """Update snapshot entries based on incoming agent topic data."""
        if topic == "perception":
            self._belief_state.detections = data.get("detections", [])
            self._belief_state.scene_caption = data.get("scene_caption", "")
            self._belief_state.camera_frame_idx = data.get("frame_idx", self._belief_state.camera_frame_idx)
        elif topic == "context":
            self._belief_state.scene_graph = data.get("scene_graph", {})
        elif topic == "v2x":
            self._belief_state.v2x_tracks = data.get("v2x_tracks", {})
            self._belief_state.fused_state = data.get("fused_state", {})
        elif topic == "ego_telemetry":
            self._belief_state.ego_speed_mps = data.get("speed_mps", 12.0)
            self._belief_state.road_type = data.get("road_type", "urban_intersection")
        elif topic == "risk":
            self._belief_state.risk_scores = data.get("risk_scores", {})
            self._belief_state.active_hazards = data.get("active_hazards", [])
        elif topic == "explanation":
            self._belief_state.alerts = data.get("alerts", [])

    def step_cycle(self) -> BeliefStateSnapshot:
        """Advance the bus sensing cycle by 1 tick (10 Hz)."""
        self.current_cycle += 1
        self.current_time = time.time()
        self._belief_state.cycle_idx = self.current_cycle
        self._belief_state.timestamp = self.current_time
        return self.get_snapshot()

    def get_snapshot(self) -> BeliefStateSnapshot:
        """Return a read-only deepcopy of the current fused belief state."""
        return copy.deepcopy(self._belief_state)

    def reset(self):
        """Reset the belief state bus."""
        self.current_cycle = 0
        self.current_time = time.time()
        self._belief_state = BeliefStateSnapshot(cycle_idx=0, timestamp=self.current_time)
        self._message_history.clear()
