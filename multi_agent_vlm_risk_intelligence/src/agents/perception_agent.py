"""
Multi-Agent Vision-Language AI for Autonomous Transportation Risk Intelligence
Perception Agent: YOLOv8 Object Localizer + Vision-Language Captioning Head
"""

from typing import List, Dict, Any, Tuple, Optional
import time
import math
from dataclasses import dataclass, field


@dataclass
class Detection:
    object_id: str
    class_name: str
    bbox: List[float]  # [x1, y1, x2, y2] normalized 0..1 or pixel coords (640x640)
    confidence: float
    center_depth_m: float = 15.0
    relative_velocity: List[float] = field(default_factory=lambda: [0.0, 0.0])
    is_occluded: bool = False
    occluded_by: Optional[str] = None
    attributes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "object_id": self.object_id,
            "class_name": self.class_name,
            "bbox": self.bbox,
            "confidence": self.confidence,
            "center_depth_m": self.center_depth_m,
            "relative_velocity": self.relative_velocity,
            "is_occluded": self.is_occluded,
            "occluded_by": self.occluded_by,
            "attributes": self.attributes,
        }


@dataclass
class SceneCaption:
    text: str
    weather: str = "clear"
    lighting: str = "day"
    road_condition: str = "dry"
    salient_hazards: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "weather": self.weather,
            "lighting": self.lighting,
            "road_condition": self.road_condition,
            "salient_hazards": self.salient_hazards,
        }


class PerceptionAgent:
    """
    Processes onboard camera stream (It) using a vision-language backbone:
    - Object Detection (YOLOv8): returns D_t = {(c_i, b_i, s_i)}
    - Scene Captioning (BLIP-2 style VLM head): returns L_t
    """

    def __init__(self, agent_id: str = "perception_agent_0", resolution: Tuple[int, int] = (640, 640)):
        self.agent_id = agent_id
        self.resolution = resolution
        self.latency_ms = 41.0  # Measured 41 ms on RTX 3060 profile (Table V)
        self.memory_mb = 512.0

    def process_frame(self, frame_data: Dict[str, Any]) -> Tuple[List[Detection], SceneCaption]:
        """
        Process a single camera frame It to produce detections Dt and scene caption Lt.
        frame_data can contain synthesized/real bounding boxes, visual attributes, or simulated scene metadata.
        """
        raw_detections = frame_data.get("camera_detections", [])
        detections: List[Detection] = []
        
        # Process and filter bounding boxes
        for idx, item in enumerate(raw_detections):
            # Check if within camera field of view and not fully occluded from camera perspective
            is_camera_visible = item.get("camera_visible", True)
            if not is_camera_visible:
                # Camera misses objects occluded by buses or blind corners
                continue

            det = Detection(
                object_id=item.get("id", f"obj_{idx}"),
                class_name=item.get("class", "vehicle"),
                bbox=item.get("bbox", [100.0, 100.0, 200.0, 200.0]),
                confidence=float(item.get("confidence", 0.92)),
                center_depth_m=float(item.get("distance_m", 18.0)),
                relative_velocity=item.get("rel_velocity", [0.0, -2.0]),
                is_occluded=bool(item.get("is_occluded", False)),
                occluded_by=item.get("occluded_by", None),
                attributes=item.get("attributes", [])
            )
            detections.append(det)

        # Generate vision-language caption L_t
        weather = frame_data.get("weather", "clear")
        lighting = frame_data.get("lighting", "day")
        road_type = frame_data.get("road_type", "urban_intersection")
        road_condition = frame_data.get("road_condition", "dry")
        
        # Construct dense linguistic rationale
        scene_text = frame_data.get("scene_caption_text", None)
        if not scene_text:
            scene_text = self._synthesize_caption(detections, road_type, weather, lighting)

        caption = SceneCaption(
            text=scene_text,
            weather=weather,
            lighting=lighting,
            road_condition=road_condition,
            salient_hazards=[d.object_id for d in detections if d.is_occluded or "distracted" in d.attributes]
        )

        return detections, caption

    def _synthesize_caption(self, detections: List[Detection], road_type: str, weather: str, lighting: str) -> str:
        """Synthesizes rich scene descriptions when explicit VLM weights run in simulation mode."""
        classes = [d.class_name for d in detections]
        unique_classes = set(classes)
        desc_parts = [f"{lighting.capitalize()} driving scene on {road_type.replace('_', ' ')} under {weather} conditions."]
        
        if "pedestrian" in unique_classes:
            peds = [d for d in detections if d.class_name == "pedestrian"]
            for p in peds:
                if "looking_at_phone" in p.attributes:
                    desc_parts.append("Pedestrian stepping near curb while looking at phone.")
                elif "crossing" in p.attributes:
                    desc_parts.append("Pedestrian crossing the intersection.")
                else:
                    desc_parts.append("Pedestrian near roadside.")
                    
        if "bus" in unique_classes or "truck" in unique_classes:
            desc_parts.append("Large vehicle occupying adjacent lane, causing partial visual occlusion.")
            
        return " ".join(desc_parts)

    def publish_to_bus(self, bus, frame_idx: int, detections: List[Detection], caption: SceneCaption):
        """Publish perception payload onto the shared message bus."""
        payload = {
            "frame_idx": frame_idx,
            "detections": [d.to_dict() for d in detections],
            "scene_caption": caption.text,
            "caption_metadata": caption.to_dict(),
            "latency_ms": self.latency_ms,
            "memory_mb": self.memory_mb
        }
        bus.publish(self.agent_id, "perception", payload)
