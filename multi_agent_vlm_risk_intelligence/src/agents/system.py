"""
Multi-Agent Vision-Language AI for Autonomous Transportation Risk Intelligence
System Orchestrator: Executes Algorithm 1 (Cooperative Multi-Agent Risk-Fusion Loop)
"""

from typing import List, Dict, Any, Tuple, Optional
import time
from .bus import SharedBeliefStateBus, BeliefStateSnapshot
from .perception_agent import PerceptionAgent, Detection, SceneCaption
from .context_agent import ContextAgent, SceneGraph
from .v2x_agent import V2XCommunicationAgent, BSMMessage, SPaTMessage
from .risk_agent import RiskAssessmentAgent, RiskScore
from .explanation_agent import ExplanationAgent, GroundedAlert


class MultiAgentRiskIntelligenceSystem:
    """
    Unified Multi-Agent Architecture coordinating:
    1. Perception Agent (YOLOv8 + VLM captioner)
    2. Context Agent (Dynamic Scene Graph Gt)
    3. V2X Communication Agent (Kalman Filter state fusion x_hat_t)
    4. Risk Assessment & Explanation Agent (Multimodal Transformer + Grounded Alerts)
    All communicating over a 10 Hz Shared Belief State Bus.
    """

    def __init__(self, use_v2x: bool = True, use_context_graph: bool = True, use_explanation: bool = True):
        self.use_v2x = use_v2x
        self.use_context_graph = use_context_graph
        self.use_explanation = use_explanation

        # Shared bus
        self.bus = SharedBeliefStateBus(cycle_freq_hz=10.0)

        # Instantiate 4 specialized agents
        self.perception_agent = PerceptionAgent(agent_id="perception_agent")
        self.context_agent = ContextAgent(agent_id="context_agent")
        self.v2x_agent = V2XCommunicationAgent(agent_id="v2x_agent")
        self.risk_agent = RiskAssessmentAgent(agent_id="risk_agent")
        self.explanation_agent = ExplanationAgent(agent_id="explanation_agent")

    def run_sensing_cycle(
        self,
        frame_idx: int,
        camera_frame_data: Dict[str, Any],
        incoming_bsms: Optional[List[BSMMessage]] = None,
        incoming_spat: Optional[SPaTMessage] = None,
        ego_speed_mps: float = 12.0,
        road_type: str = "urban_intersection"
    ) -> Dict[str, Any]:
        """
        Executes 1 cycle of Algorithm 1:
        1. Perception Agent processes camera frame It -> Dt, Lt
        2. Context Agent constructs dynamic scene graph Gt
        3. V2X Agent fuses BSM/SPaT streams -> x_hat_t
        4. Risk Assessment Agent scores objects -> r_{i,t}
        5. Explanation Agent triggers grounded alerts for objects crossing tau_t
        """
        start_time = time.time()
        
        # Step 0: Publish Ego Telemetry
        self.bus.publish("telemetry", "ego_telemetry", {
            "speed_mps": ego_speed_mps,
            "road_type": road_type
        })

        # Step 1: Perception Agent (It -> Dt, Lt)
        detections, scene_caption = self.perception_agent.process_frame(camera_frame_data)
        self.perception_agent.publish_to_bus(self.bus, frame_idx, detections, scene_caption)

        # Step 2: V2X Communication Agent (Zt -> x_hat_t)
        v2x_tracks = {}
        if self.use_v2x and incoming_bsms is not None:
            v2x_tracks = self.v2x_agent.process_cycle(incoming_bsms, incoming_spat)
            self.v2x_agent.publish_to_bus(self.bus, v2x_tracks)
        else:
            self.v2x_agent.publish_to_bus(self.bus, {})

        # Step 3: Context Agent (Dt, Lt, x_hat_t -> Gt)
        if self.use_context_graph:
            raw_dets = [d.to_dict() for d in detections]
            scene_graph = self.context_agent.construct_scene_graph(
                detections=raw_dets,
                scene_caption=scene_caption.text,
                ego_speed_mps=ego_speed_mps,
                v2x_tracks=v2x_tracks if self.use_v2x else None
            )
            self.context_agent.publish_to_bus(self.bus, scene_graph)
            scene_graph_dict = scene_graph.to_dict()
        else:
            # Ablation without context graph (raw flat detections)
            nodes = {d.object_id: {"node_id": d.object_id, "category": d.class_name, "position": [0, d.center_depth_m], "velocity": d.relative_velocity, "attributes": d.to_dict()} for d in detections}
            scene_graph_dict = {"nodes": nodes, "edges": [], "num_nodes": len(nodes), "num_edges": 0}
            self.bus.publish("context_agent", "context", {"scene_graph": scene_graph_dict})

        # Step 4: Risk Assessment Agent (Gt, x_hat_t -> r_{i,t})
        risk_scores, active_hazards = self.risk_agent.evaluate_risk(
            scene_graph=scene_graph_dict,
            fused_tracks=v2x_tracks,
            scene_caption=scene_caption.text,
            ego_speed_mps=ego_speed_mps,
            road_type=road_type
        )
        self.risk_agent.publish_to_bus(self.bus, risk_scores, active_hazards)

        # Step 5: Explanation Agent (r_{i,t} > tau_t -> Alert)
        alerts: List[GroundedAlert] = []
        if self.use_explanation and len(active_hazards) > 0:
            hazards_dicts = [h.to_dict() for h in active_hazards]
            alerts = self.explanation_agent.process_active_hazards(
                active_hazards=hazards_dicts,
                scene_graph=scene_graph_dict,
                ego_speed_mps=ego_speed_mps
            )
            self.explanation_agent.publish_to_bus(self.bus, alerts)
        else:
            self.explanation_agent.publish_to_bus(self.bus, [])

        # Advance bus cycle
        snapshot = self.bus.step_cycle()
        cycle_latency_ms = (time.time() - start_time) * 1000.0

        return {
            "cycle_idx": snapshot.cycle_idx,
            "detections": [d.to_dict() for d in detections],
            "scene_caption": scene_caption.to_dict(),
            "scene_graph": scene_graph_dict,
            "v2x_tracks": v2x_tracks,
            "risk_scores": risk_scores,
            "active_hazards": [h.to_dict() for h in active_hazards],
            "alerts": [a.to_dict() for a in alerts],
            "cycle_latency_ms": cycle_latency_ms,
            "snapshot": snapshot
        }

    def reset(self):
        """Reset entire multi-agent system state."""
        self.bus.reset()
        self.v2x_agent.tracked_objects.clear()
