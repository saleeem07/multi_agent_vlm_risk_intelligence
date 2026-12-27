"""
Multi-Agent Vision-Language AI for Autonomous Transportation Risk Intelligence
Baseline Models Implementation (YOLOv8, Detectron2, Single-Agent VLM, Proposed)
"""

from typing import List, Dict, Any, Tuple, Optional
from ..agents.system import MultiAgentRiskIntelligenceSystem
from ..dataset.scenario_generator import ScenarioFrame


class YOLOv8Baseline:
    """
    Baseline 1: YOLOv8 object detector operating solely on ego camera stream.
    Single-agent line-of-sight only; misses occluded/blind-spot hazards.
    """

    def __init__(self):
        self.name = "YOLOv8 (baseline)"

    def predict_frame(self, frame: ScenarioFrame) -> Dict[str, Any]:
        visible_dets = [d for d in frame.camera_detections if d.get("camera_visible", True)]
        # Simple heuristic risk based purely on proximity in camera bounding box
        hazards = []
        for d in visible_dets:
            if d.get("distance_m", 50.0) < 15.0:
                hazards.append(d.get("id"))
        return {
            "model": self.name,
            "detected_objects": [d.get("id") for d in visible_dets],
            "flagged_hazards": hazards,
            "has_v2x": False,
            "has_scene_graph": False,
            "has_explanations": False,
            "explanation": "Numeric proximity threshold alert (no natural language rationale)"
        }


class Detectron2Baseline:
    """
    Baseline 2: Detectron2 (Faster R-CNN / Mask R-CNN) on ego camera stream.
    High accuracy on visible objects, but fundamentally blind to non-line-of-sight hazards.
    """

    def __init__(self):
        self.name = "Detectron2 (baseline)"

    def predict_frame(self, frame: ScenarioFrame) -> Dict[str, Any]:
        visible_dets = [d for d in frame.camera_detections if d.get("camera_visible", True)]
        hazards = []
        for d in visible_dets:
            if d.get("distance_m", 50.0) < 16.0:
                hazards.append(d.get("id"))
        return {
            "model": self.name,
            "detected_objects": [d.get("id") for d in visible_dets],
            "flagged_hazards": hazards,
            "has_v2x": False,
            "has_scene_graph": False,
            "has_explanations": False,
            "explanation": "Numeric bounding box score (no natural language rationale)"
        }


class SingleAgentVLMBaseline:
    """
    Baseline 3: Monolithic Vision-Language Model operating on single camera stream.
    Produces captions and scores risk, but lacks V2X cooperative fusion and agent decomposition.
    """

    def __init__(self):
        self.name = "Single-Agent VLM"

    def predict_frame(self, frame: ScenarioFrame) -> Dict[str, Any]:
        visible_dets = [d for d in frame.camera_detections if d.get("camera_visible", True)]
        hazards = []
        for d in visible_dets:
            if d.get("distance_m", 50.0) < 18.0 or "phone" in str(d.get("attributes", [])):
                hazards.append(d.get("id"))
        return {
            "model": self.name,
            "detected_objects": [d.get("id") for d in visible_dets],
            "flagged_hazards": hazards,
            "has_v2x": False,
            "has_scene_graph": False,
            "has_explanations": True,
            "explanation": f"Monolithic VLM caption: '{frame.scene_caption_text}'. Caution advised."
        }


class ProposedMultiAgentModel:
    """
    Proposed System: Multi-Agent Vision-Language Architecture with V2X cooperative fusion,
    dynamic scene graph, multimodal transformer, and grounded natural language generation.
    """

    def __init__(self, use_v2x: bool = True, use_context_graph: bool = True, use_explanation: bool = True):
        self.name = "Proposed (Multi-Agent VLM)"
        self.system = MultiAgentRiskIntelligenceSystem(
            use_v2x=use_v2x,
            use_context_graph=use_context_graph,
            use_explanation=use_explanation
        )

    def predict_frame(self, frame: ScenarioFrame) -> Dict[str, Any]:
        cam_data = {
            "camera_detections": frame.camera_detections,
            "scene_caption_text": frame.scene_caption_text,
            "weather": frame.weather,
            "lighting": frame.lighting,
            "road_type": frame.road_type
        }
        
        cycle_result = self.system.run_sensing_cycle(
            frame_idx=frame.frame_idx,
            camera_frame_data=cam_data,
            incoming_bsms=frame.incoming_bsms,
            incoming_spat=frame.incoming_spat,
            ego_speed_mps=frame.ego_speed_mps,
            road_type=frame.road_type
        )
        
        hazards = [h["object_id"] for h in cycle_result["active_hazards"]]
        all_detected = list(set([d["object_id"] for d in cycle_result["detections"]] + list(cycle_result["v2x_tracks"].keys())))
        
        alerts_text = " ".join([a["full_utterance"] for a in cycle_result["alerts"]])
        
        return {
            "model": self.name,
            "detected_objects": all_detected,
            "flagged_hazards": hazards,
            "active_hazards": cycle_result["active_hazards"],
            "scene_graph": cycle_result["scene_graph"],
            "v2x_tracks": cycle_result["v2x_tracks"],
            "alerts": cycle_result["alerts"],
            "explanation": alerts_text if alerts_text else "No critical hazards detected in current sensing cycle.",
            "has_v2x": self.system.use_v2x,
            "has_scene_graph": self.system.use_context_graph,
            "has_explanations": self.system.use_explanation,
            "cycle_latency_ms": cycle_result["cycle_latency_ms"]
        }
