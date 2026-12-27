"""
Multi-Agent Vision-Language AI for Autonomous Transportation Risk Intelligence
Synthetic Scenario & V2X Stream Generator (BDD100K + nuScenes + SUMO Simulator)
"""

from typing import List, Dict, Any, Tuple, Optional
import math
import random
from dataclasses import dataclass, field
from ..agents.v2x_agent import BSMMessage, SPaTMessage


@dataclass
class ScenarioFrame:
    frame_idx: int
    timestamp: float
    road_type: str
    weather: str
    lighting: str
    ego_speed_mps: float
    camera_detections: List[Dict[str, Any]]
    scene_caption_text: str
    incoming_bsms: List[BSMMessage]
    incoming_spat: Optional[SPaTMessage]
    ground_truth_hazards: List[str]
    is_hazard_frame: bool
    scenario_name: str


@dataclass
class DrivingScenario:
    scenario_id: str
    name: str
    road_type: str
    num_frames: int
    frames: List[ScenarioFrame] = field(default_factory=list)


class ScenarioGenerator:
    def __init__(self, seed: int = 42):
        random.seed(seed)

    def generate_table_vi_case_study(self) -> DrivingScenario:
        scenario = DrivingScenario(
            scenario_id="scenario_table_vi_occluded_pedestrian",
            name="Table VI Case Study: Occluded Pedestrian at Urban Intersection",
            road_type="urban_intersection",
            num_frames=10
        )

        for t in range(10):
            time_val = float(t * 0.1)
            dist_to_intersection = 25.0 - (t * 1.2)
            bus_dist = max(10.0, 18.0 - (t * 0.2))
            ped_dist = 12.0

            camera_dets = [
                {
                    "id": "bus_0",
                    "class": "bus",
                    "bbox": [320.0, 180.0, 580.0, 480.0],
                    "confidence": 0.96,
                    "distance_m": bus_dist,
                    "rel_velocity": [0.0, 0.0],
                    "camera_visible": True,
                    "is_occluded": False,
                    "attributes": ["stationary", "right_lane", "visual_blocker"]
                },
                {
                    "id": "ped_crosswalk_1",
                    "class": "pedestrian",
                    "bbox": [0.0, 0.0, 0.0, 0.0],
                    "confidence": 0.0,
                    "distance_m": ped_dist,
                    "rel_velocity": [1.2, 0.0],
                    "camera_visible": False,
                    "is_occluded": True,
                    "occluded_by": "bus_0",
                    "attributes": ["approaching_crosswalk", "looking_at_phone"]
                }
            ]

            rsu_bsm = BSMMessage(
                station_id="ped_crosswalk_1",
                timestamp=time_val,
                position=[3.5 - (t * 0.12), ped_dist],
                velocity=[-1.2, 0.0],
                heading_deg=270.0,
                acceleration_mps2=0.0,
                vehicle_type="rsu_detection",
                is_occluded_from_ego=True,
                perceived_hazards=[{"type": "crosswalk_pedestrian", "urgency": "high"}]
            )

            bus_bsm = BSMMessage(
                station_id="bus_0",
                timestamp=time_val,
                position=[4.0, bus_dist],
                velocity=[0.0, 0.0],
                heading_deg=0.0,
                acceleration_mps2=0.0,
                vehicle_type="bus",
                is_occluded_from_ego=False
            )

            spat = SPaTMessage(
                intersection_id="int_main_crosswalk",
                timestamp=time_val,
                active_phase="green",
                time_to_change_s=14.0,
                crosswalk_occupied=True
            )

            frame = ScenarioFrame(
                frame_idx=t,
                timestamp=time_val,
                road_type="urban_intersection",
                weather="clear",
                lighting="day",
                ego_speed_mps=12.0,
                camera_detections=camera_dets,
                scene_caption_text="Day driving scene on urban intersection under clear conditions. Large vehicle occupying adjacent lane, causing partial visual occlusion.",
                incoming_bsms=[bus_bsm, rsu_bsm],
                incoming_spat=spat,
                ground_truth_hazards=["ped_crosswalk_1"],
                is_hazard_frame=True,
                scenario_name=scenario.name
            )
            scenario.frames.append(frame)

        return scenario

    def generate_batch_scenarios(self, num_scenarios: int = 40) -> List[DrivingScenario]:
        scenarios: List[DrivingScenario] = []
        scenarios.append(self.generate_table_vi_case_study())

        road_types = ["urban_intersection", "highway_merge", "residential"]
        weathers = ["clear", "rainy", "night"]

        for s_idx in range(1, num_scenarios):
            road = road_types[s_idx % len(road_types)]
            weather = weathers[(s_idx // 3) % len(weathers)]
            lighting = "night" if weather == "night" else ("day" if s_idx % 2 == 0 else "dusk")
            has_occlusion_hazard = (s_idx % 4 == 0)
            
            scen_name = f"SUMO Scenario {s_idx:02d} ({road}, {weather}, {'Hazard' if has_occlusion_hazard else 'Routine'})"
            scenario = DrivingScenario(
                scenario_id=f"scen_{s_idx:03d}",
                name=scen_name,
                road_type=road,
                num_frames=15
            )

            ego_speed = 14.0 if road == "highway_merge" else (10.0 if road == "residential" else 12.0)

            for t in range(15):
                cam_dets = []
                bsms = []
                gt_hazards = []

                lead_dist = 22.0 - (t * 0.1)
                cam_dets.append({
                    "id": f"veh_lead_{s_idx}",
                    "class": "vehicle",
                    "bbox": [280, 200, 360, 310],
                    "confidence": 0.94,
                    "distance_m": lead_dist,
                    "rel_velocity": [0.0, -0.5],
                    "camera_visible": True,
                    "is_occluded": False,
                    "attributes": ["following"]
                })
                bsms.append(BSMMessage(
                    station_id=f"veh_lead_{s_idx}",
                    timestamp=t * 0.1,
                    position=[0.0, lead_dist],
                    velocity=[0.0, ego_speed - 0.5],
                    heading_deg=0.0,
                    acceleration_mps2=0.0,
                    vehicle_type="car"
                ))

                if has_occlusion_hazard:
                    hazard_id = f"hazard_target_{s_idx}"
                    gt_hazards.append(hazard_id)
                    
                    if road == "highway_merge":
                        merge_x = 4.0 - (t * 0.3)
                        merge_y = 15.0 - (t * 0.5)
                        cam_dets.append({
                            "id": "truck_adj",
                            "class": "truck",
                            "bbox": [400, 160, 600, 420],
                            "confidence": 0.93,
                            "distance_m": 18.0,
                            "rel_velocity": [0.0, 0.0],
                            "camera_visible": True,
                            "is_occluded": False,
                            "attributes": ["right_lane"]
                        })
                        bsms.append(BSMMessage(
                            station_id=hazard_id,
                            timestamp=t * 0.1,
                            position=[merge_x, merge_y],
                            velocity=[-2.5, -4.0],
                            heading_deg=315.0,
                            acceleration_mps2=-1.0,
                            vehicle_type="car",
                            is_occluded_from_ego=True
                        ))
                    else:
                        ped_x = 5.0 - (t * 0.4)
                        ped_y = 14.0
                        bsms.append(BSMMessage(
                            station_id=hazard_id,
                            timestamp=t * 0.1,
                            position=[ped_x, ped_y],
                            velocity=[-1.2, 0.0],
                            heading_deg=270.0,
                            acceleration_mps2=0.0,
                            vehicle_type="rsu_detection",
                            is_occluded_from_ego=True
                        ))

                frame = ScenarioFrame(
                    frame_idx=t,
                    timestamp=t * 0.1,
                    road_type=road,
                    weather=weather,
                    lighting=lighting,
                    ego_speed_mps=ego_speed,
                    camera_detections=cam_dets,
                    scene_caption_text=f"{lighting.capitalize()} driving on {road.replace('_', ' ')} under {weather} conditions.",
                    incoming_bsms=bsms,
                    incoming_spat=None,
                    ground_truth_hazards=gt_hazards,
                    is_hazard_frame=len(gt_hazards) > 0,
                    scenario_name=scen_name
                )
                scenario.frames.append(frame)

            scenarios.append(scenario)

        return scenarios