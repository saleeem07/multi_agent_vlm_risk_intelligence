"""
Multi-Agent Vision-Language AI for Autonomous Transportation Risk Intelligence
Context Agent: Dynamic Scene Graph Construction (Gt = (Vt, Et))
"""

from typing import List, Dict, Any, Tuple, Optional
import math
from dataclasses import dataclass, field


@dataclass
class SceneNode:
    node_id: str
    category: str  # "ego_vehicle", "vehicle", "pedestrian", "bus", "truck", "cyclist", "rsu", "traffic_light", "crosswalk"
    attributes: Dict[str, Any] = field(default_factory=dict)
    position: List[float] = field(default_factory=lambda: [0.0, 0.0])  # relative coordinates (x, y) in meters
    velocity: List[float] = field(default_factory=lambda: [0.0, 0.0])  # (vx, vy) in m/s
    feature_dim: int = 128

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "category": self.category,
            "attributes": self.attributes,
            "position": self.position,
            "velocity": self.velocity,
        }


@dataclass
class SceneEdge:
    source_id: str
    target_id: str
    relation_type: str  # "approaching", "occluded-by", "yielding-to", "following", "crossing", "in-front-of", "adjacent-to"
    weight: float = 1.0
    attributes: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_id": self.source_id,
            "target_id": self.target_id,
            "relation_type": self.relation_type,
            "weight": self.weight,
            "attributes": self.attributes,
        }


@dataclass
class SceneGraph:
    nodes: Dict[str, SceneNode] = field(default_factory=dict)
    edges: List[SceneEdge] = field(default_factory=list)

    def add_node(self, node: SceneNode):
        self.nodes[node.node_id] = node

    def add_edge(self, edge: SceneEdge):
        self.edges.append(edge)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "nodes": {k: v.to_dict() for k, v in self.nodes.items()},
            "edges": [e.to_dict() for e in self.edges],
            "num_nodes": len(self.nodes),
            "num_edges": len(self.edges)
        }


class ContextAgent:
    """
    Constructs dynamic scene graph Gt = (Vt, Et) from camera detections Dt,
    scene caption Lt, and ego status.
    """

    def __init__(self, agent_id: str = "context_agent_0"):
        self.agent_id = agent_id
        self.latency_ms = 6.0  # Measured 6 ms (Table V)
        self.memory_mb = 48.0

    def construct_scene_graph(
        self,
        detections: List[Dict[str, Any]],
        scene_caption: str,
        ego_speed_mps: float = 12.0,
        v2x_tracks: Optional[Dict[str, Any]] = None
    ) -> SceneGraph:
        """
        Builds the structured dynamic scene graph containing nodes and spatial-semantic relations.
        """
        graph = SceneGraph()

        # 1. Add Ego Vehicle Node
        ego_node = SceneNode(
            node_id="ego_vehicle",
            category="ego_vehicle",
            attributes={"speed_mps": ego_speed_mps, "role": "self"},
            position=[0.0, 0.0],
            velocity=[0.0, ego_speed_mps]
        )
        graph.add_node(ego_node)

        # 2. Add Detected Obstacle Nodes (from Camera and V2X)
        all_objects = {}
        
        # From camera perception
        for d in detections:
            obj_id = d.get("object_id", "unknown")
            dist = d.get("center_depth_m", 15.0)
            rel_vel = d.get("relative_velocity", [0.0, -1.0])
            category = d.get("class_name", "vehicle")
            attrs = {
                "confidence": d.get("confidence", 0.9),
                "is_occluded": d.get("is_occluded", False),
                "occluded_by": d.get("occluded_by", None),
                "attributes": d.get("attributes", []),
                "source": "camera"
            }
            # Approximate relative position in front of ego (x=0, y=dist)
            pos = [0.0, float(dist)]
            node = SceneNode(
                node_id=obj_id,
                category=category,
                attributes=attrs,
                position=pos,
                velocity=rel_vel
            )
            graph.add_node(node)
            all_objects[obj_id] = node

        # Merge additional objects known from V2X (including occluded / non-line-of-sight)
        if v2x_tracks:
            for obj_id, track in v2x_tracks.items():
                if obj_id not in all_objects:
                    v2x_pos = track.get("position", [0.0, 20.0])
                    v2x_vel = track.get("velocity", [0.0, 0.0])
                    category = track.get("class_name", "pedestrian")
                    node = SceneNode(
                        node_id=obj_id,
                        category=category,
                        attributes={
                            "source": "v2x_fused",
                            "confidence": track.get("confidence", 0.95),
                            "is_occluded": track.get("is_occluded", True),
                            "occluded_by": track.get("occluded_by", "bus_0"),
                            "rsu_detected": track.get("rsu_detected", True)
                        },
                        position=v2x_pos,
                        velocity=v2x_vel
                    )
                    graph.add_node(node)
                    all_objects[obj_id] = node

        # 3. Derive Spatial and Semantic Edges (Relations)
        # Ego <-> Objects
        for obj_id, node in all_objects.items():
            dist = math.sqrt(node.position[0]**2 + node.position[1]**2)
            rel_vy = node.velocity[1]
            
            # Relation: approaching
            if rel_vy < -0.5 or (node.position[1] > 0 and ego_speed_mps > 5.0 and dist < 35.0):
                graph.add_edge(SceneEdge(
                    source_id=obj_id,
                    target_id="ego_vehicle",
                    relation_type="approaching",
                    weight=max(0.1, 1.0 - (dist / 50.0)),
                    attributes={"distance_m": dist}
                ))

            # Relation: in-front-of
            if abs(node.position[0]) < 2.5 and node.position[1] > 0:
                graph.add_edge(SceneEdge(
                    source_id=obj_id,
                    target_id="ego_vehicle",
                    relation_type="in-front-of",
                    weight=1.0
                ))

            # Relation: crossing (for pedestrians / cyclists)
            if node.category in ["pedestrian", "cyclist"] and abs(node.velocity[0]) > 0.3:
                graph.add_edge(SceneEdge(
                    source_id=obj_id,
                    target_id="ego_vehicle",
                    relation_type="crossing",
                    weight=0.95
                ))

        # Object <-> Object Relations (e.g. Occlusion & Yielding)
        obj_list = list(all_objects.values())
        for i in range(len(obj_list)):
            for j in range(len(obj_list)):
                if i == j:
                    continue
                n1, n2 = obj_list[i], obj_list[j]
                
                # Check for occluded-by relation
                # If n2 is a large vehicle (bus/truck) and n1 is behind or adjacent to n2 relative to ego
                if n2.category in ["bus", "truck", "van"]:
                    if n1.attributes.get("occluded_by") == n2.node_id or (
                        n1.category == "pedestrian" and abs(n1.position[1] - n2.position[1]) < 8.0 and abs(n1.position[0] - n2.position[0]) < 5.0
                    ):
                        graph.add_edge(SceneEdge(
                            source_id=n1.node_id,
                            target_id=n2.node_id,
                            relation_type="occluded-by",
                            weight=0.98,
                            attributes={"occluder": n2.node_id, "target": n1.node_id}
                        ))

                # Yielding-to relation
                if n1.category == "vehicle" and n2.category in ["pedestrian", "cyclist"]:
                    if 0 < n2.position[1] - n1.position[1] < 10.0:
                        graph.add_edge(SceneEdge(
                            source_id=n1.node_id,
                            target_id=n2.node_id,
                            relation_type="yielding-to",
                            weight=0.8
                        ))

        return graph

    def publish_to_bus(self, bus, scene_graph: SceneGraph):
        """Publish scene graph representation to the shared belief state bus."""
        payload = {
            "scene_graph": scene_graph.to_dict(),
            "latency_ms": self.latency_ms,
            "memory_mb": self.memory_mb
        }
        bus.publish(self.agent_id, "context", payload)
