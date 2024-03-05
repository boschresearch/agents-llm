# Copyright (c) 2025 Robert Bosch GmbH
# SPDX-License-Identifier: AGPL-3.0

"""Utility functions for transforming a nuplan scenario into a text-based representation."""

import math
import logging
import statistics
from copy import deepcopy
from typing import Dict, Tuple, Any

import numpy as np
import os
from collections import defaultdict

from dotenv import load_dotenv, find_dotenv

from nuplan.database.nuplan_db.nuplan_db_utils import get_lidarpc_sensor_data
from nuplan.database.nuplan_db.nuplan_scenario_queries import (
    get_sensor_data_token_timestamp_from_db,
    get_sensor_token_map_name_from_db
    )

from nuplan.common.maps.maps_datatypes import TrafficLightStatusType
import shapely.geometry as geom
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from nuplan.common.actor_state.state_representation import Point2D
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario import NuPlanScenario


load_dotenv(find_dotenv())

logger = logging.getLogger(__name__)


def get_scenario_from_nuplan(token: str, logdb_file: str, map_limits: Tuple[float,float,float,float]) -> str:
    """Get text-based scenario description from NuPlan using the scenario token.

    Args:
        token (str): The scenario token.
        logdb_file (str): Name of nuPlan log database file for the given token.
        map_limits: Tuple of limits (x_min, x_max, y_min, y_max) how much around ego to extract.
    
    Returns:
        str: Text based scenario representation.
    """
    # construct nuplan scenario object
    data_root = os.getenv("NUPLAN_DATA_ROOT")
    logdb_dir = os.path.join(data_root, os.getenv("NUPLAN_LOGDB_DIR"), logdb_file)
    map_root = os.path.join(data_root, "maps")
    iteration = 0

    timestamp = get_sensor_data_token_timestamp_from_db(logdb_dir, get_lidarpc_sensor_data(), token)
    map_name = get_sensor_token_map_name_from_db(logdb_dir, get_lidarpc_sensor_data(), token)
    nuplan_scenario = NuPlanScenario(
        data_root=data_root,
        log_file_load_path=logdb_dir,
        initial_lidar_token=token,
        initial_lidar_timestamp=timestamp,
        scenario_type="dummy",  # TODO: what is this?
        map_root=map_root,
        map_version='nuplan-maps-v1.0',
        map_name=map_name,
        scenario_extraction_info=None,  # if this is NONE, then only iteration=0 is extracted. Nothing else.  # ScenarioExtractionInfo(DEFAULT_SCENARIO_NAME, scenario_duration= scenario_duration, extraction_offset= extraction_offset, subsample_ratio= subsample_ratio),
        ego_vehicle_parameters=get_pacifica_parameters(), #this is fixed ego vehicle
    )

    # extract map elements around ego vehicle
    ego_state = nuplan_scenario.get_ego_state_at_iteration(iteration=iteration)
    x_ego = ego_state.car_footprint.center.point.x
    y_ego = ego_state.car_footprint.center.point.y
    x_min, x_max, y_min, y_max = map_limits
    patch = geom.box(x_ego - x_min - 15, y_ego - y_min - 15, x_ego + x_max + 15, y_ego + y_max + 15)
    map_api = nuplan_scenario.map_api
    map_elements_dict = {
        "Lane": map_api._get_proximity_map_object(patch=patch, layer=SemanticMapLayer.LANE),
        "Lane_connector": map_api._get_proximity_map_object(patch=patch, layer=SemanticMapLayer.LANE_CONNECTOR),
        "Walkway": map_api._get_proximity_map_object(patch=patch, layer=SemanticMapLayer.WALKWAYS),
        "Crosswalk": map_api._get_proximity_map_object(patch=patch, layer=SemanticMapLayer.CROSSWALK),
        "Carpark": map_api._get_proximity_map_object(patch=patch, layer=SemanticMapLayer.CARPARK_AREA),
        "Intersection": map_api._get_proximity_map_object(patch=patch, layer=SemanticMapLayer.INTERSECTION),
    }
    map_elements_dict["Lane_polygon"] = [lane.polygon for lane in map_elements_dict["Lane"]]  # TODO: check if needed

    # process map elements
    ego_pos = Point2D(x_ego, y_ego)
    ego_yaw = ego_state.car_footprint.center.heading
    lanes, lane_id2name, lane_name2id = process_lanes(
        ego_pos, ego_yaw, map_elements_dict["Lane"], map_limits
    )
    lane_connectors, lane_connector_id2name, lane_connector_name2id = process_lane_connectors(
        ego_pos, ego_yaw, map_elements_dict["Lane_connector"], map_limits, lane_id2name, list(nuplan_scenario.get_traffic_light_status_at_iteration(iteration=iteration)))

    # TODO: process polygon map objects (walkways, crosswalks, carparks, intersections, lane polygons)

    # Process vectors representing the ego agent's position and properties
    ego_dict = {
        "Agent1": [
            "EGO_VEHICLE",
            round(0.0, 1),  # x 
            round(0.0, 1),  # y
            round(0.0, 1),  # yaw
            round(ego_state.car_footprint.vehicle_parameters.width, 1),
            round(ego_state.car_footprint.vehicle_parameters.length, 1),
            round(math.sqrt(ego_state.dynamic_car_state.rear_axle_velocity_2d._x**2 + ego_state.dynamic_car_state.rear_axle_velocity_2d._y**2), 1),
            find_map_element(ego_pos, map_elements_dict, {"Lane": lane_id2name, "Lane_connector": lane_connector_id2name}),
        ]
    }

    # Process other agents' vectors around the ego agent (tracked agents in the scenario)
    # agent_vectors = process_agent_vectors(
    #     ego_state, tracked_agents_at_iteration, LANE_map_objects, LANE_CONNECTOR_map_objects, dict_polygon_map_objects, lane_id_lane_name_dict, lane_connector_id_name_dict, map_area_size, map_custom_min_max
    # )
    agent_dict = {}  # TODO: extract additional agents

    # Merge ego agent vectors with other agent vectors to create a unified agent vector set
    agents = {**ego_dict, **agent_dict}

    lanes, lane_connectors, agents = merge_lanes(
        lanes, lane_connectors, agents
    )

    return f'{agents} \n {lanes} \n {lane_connectors}'


def group_lane_connectors(lane_connectors: Dict[str, list], n: int):
    """Group lane connectors by their n-th element.

    Identify groups of more than one lane connector that share the same value in their n-th element.

    Args:
        lane_connector_dict (dict): Dictionary of lane connectors where each key is a connector name and each
            value is a list of attributes, with the n-th element representing an identifier for grouping.
        n: index for grouping.

    Returns:
        dict: A dictionary containing lane connectors with shared n-th elements, where the key
              is the n-th element and the value is a list of connector names sharing that element.
    """
    
    groups = defaultdict(list)  # Initialize dictionary to group connectors by their first element
    
    # Group lane connectors by their n-th element, ignoring connectors labeled as 'Lane_out_of_map_area'
    for name, value in lane_connectors.items():
        if 'Lane_out_of_map_area' not in name:
            groups[value[n]].append(name)
    
    # Filter to retain only groups with more than one connector
    groups = {k: v for k, v in groups.items() if len(v) > 1}

    return groups


def sort_lane_anchors(lane_vector: list):
    """Sort lane anchors based on lane direction.
    
    Sorts the anchor points of a lane vector based on the direction of the lane.
    Note: this function modifies the input `lane_vector` in place.

    Args:
        lane_vector (list): A list representing a lane vector, where the last element is a list of
            anchor points.
    Returns:
        list: The lane vector with its anchor points sorted based on the lane direction.
    """
    if lane_vector[1] == 'Eastwards':
        lane_vector[-1] = sorted(lane_vector[-1], key=lambda x: x[0])
    elif lane_vector[1] == 'Northwards':
        lane_vector[-1] = sorted(lane_vector[-1], key=lambda x: x[1])
    elif lane_vector[1] == 'Westwards':
        lane_vector[-1] = sorted(lane_vector[-1], key=lambda x: x[0], reverse=True)
    else:
        lane_vector[-1] = sorted(lane_vector[-1], key=lambda x: x[1], reverse=True)
    
    return lane_vector


def merge_lanes(lanes: dict, lane_connectors: dict, ego_agent_vectors: dict):
    """Merges lanes connected by straight lane connectors.

    Identifies straight lane connectors and merges the lanes connected by it.
    Also update agent placement within the newly merged lane structure.

    Args:
        lanes (dict): Dictionary containing lane vector data.
        lane_connector (dict): Dictionary containing lane connector data.
        ego_agent_vectors (dict): Dictionary containing agent vector data.

    Returns:
        tuple: Contains:
            - merged_lanes (dict): Updated lanes dictionary after merging.
            - merged_lane_connectors (dict): Updated lane connectors dictionary after merging.
            - ego_agent_vectors (dict): Updated agent vectors with new placements.
    """
    
    # Identify straight lane connectors with their start, end lanes, turn type, and path points
    straight_lane_connectors = {
        name: vector for name, vector in lane_connectors.items() if vector[3] == "Straight"
    }

    # remove connectors which have shared incomming or outgoing lanes
    same_incomming = group_lane_connectors(straight_lane_connectors, 0)
    for del_list in same_incomming.values():
        for name in del_list:
            straight_lane_connectors.pop(name, None)

    same_outgoing = group_lane_connectors(straight_lane_connectors, 1)
    for del_list in same_outgoing.values():
        for name in del_list:
            straight_lane_connectors.pop(name, None)
    
    # build registry for incomming and outgoing lanes
    in2connector = defaultdict(set)
    out2connector = defaultdict(set)
    for name, vector in straight_lane_connectors.items():
        in2connector[vector[0]].add(name)
        out2connector[vector[1]].add(name)
    
    # mapping from lane or lane connector name to agents in that lane
    lane2agents = defaultdict(list)
    for agent_name, agent_vector in ego_agent_vectors.items():
        lane2agents[agent_vector[-1]].append(agent_name)
    
    # determine set of outgoing lanes that are not incomming lanes of another connector
    # these lanes form the end of a potential chain, which is why we start with them
    # if this set is empty, it indicates that there are no connectors to merge or that
    # there are only circular chains left, which we ignore.
    chain_ends = set(out2connector.keys()) - set(in2connector.keys())
    if "lane_out_of_map_area" in out2connector:
        chain_ends.add("Lane_out_of_map_area")
    
    while chain_ends:
        for out_name in chain_ends:
            for connector_name in list(out2connector[out_name]):
                connector = straight_lane_connectors.pop(connector_name)
                in_name = connector[0]
                
                # merge lane information
                if out_name == "Lane_out_of_map_area":
                    merged_lane = lanes[in_name]
                    merged_lane[-1] = deepcopy(merged_lane[-1]) + deepcopy(lane_connectors[connector_name][-1])
                elif in_name == "Lane_out_of_map_area":
                    merged_lane = lanes[out_name]
                    merged_lane[-1] = deepcopy(lane_connectors[connector_name][-1]) + deepcopy(merged_lane[-1])
                else:
                    merged_lane = lanes[in_name]
                    merged_lane[-1] = deepcopy(merged_lane[-1]) + deepcopy(lane_connectors[connector_name][-1])
                    merged_lane[-1].extend(deepcopy(lanes[out_name][-1]))
                merged_lane = sort_lane_anchors(merged_lane)

                # update registry:
                # if incomming exists: merged lane replaces incomming
                # if incomming is out of map, but outgoing exists: merged lane replaces outgoing
                # if both incomming and outgoing are out of map: keep connector (i.e. do nothing)
                if in_name == "Lane_out_of_map_area":
                    in2connector[in_name].remove(connector_name)
                    if out_name != "Lane_out_of_map_area":
                        lanes[out_name] = merged_lane
                        lane_connectors.pop(connector_name)
                        # update agent placement connector -> outgoing
                        for agent_name in lane2agents.pop(connector_name, []):
                            ego_agent_vectors[agent_name][-1] = out_name
                            lane2agents[out_name].append(agent_name)
                else:
                    in2connector.pop(in_name)
                    lanes[in_name] = merged_lane
                    lane_connectors.pop(connector_name)
                    if out_name in lanes:
                        lanes.pop(out_name)
                    # update agent placement connector, outgoing -> incomming
                    for agent_name in lane2agents.pop(connector_name, []) + lane2agents.pop(out_name, []):
                        ego_agent_vectors[agent_name][-1] = in_name
                        lane2agents[in_name].append(agent_name)
                
                if out_name == "Lane_out_of_map_area":
                    out2connector[out_name].remove(connector_name)
                else:
                    out2connector.pop(out_name, None)
        
        # update chain_ends
        if "Lane_out_of_map_area" in in2connector and len(in2connector["Lane_out_of_map_area"]) == 0:
            in2connector.pop("Lane_out_of_map_area")
        out2connector.pop("Lane_out_of_map_area", None)
        chain_ends = set(out2connector.keys()) - set(in2connector.keys())

    return lanes, lane_connectors, ego_agent_vectors
                    

def find_map_element(point: Point2D, map_elements: Dict[str, Dict[str, Any]], id2name: Dict[str, Dict[str, str]]) -> str:
    """Finds the map element that contains the given point.

    Find the name of the map element that contains the given point (x, y) coordinates.
    Map elements are searched in the following order and the first element containing the point is returned:
    - Lanes
    - Lane connectors
    - Intersections
    - Car parks
    - Walkways
    - Crosswalks
    - Lane polygons

    Args:
        point (tuple): The point (x, y) to check.
        map_elements (dict): Dict of map element lists to search through.
        id2name (dict): Dict mapping element IDs to their names.

    Returns:
        str: The name of the map element containing the point or `"None"` if no element is found.
    """
    for element_type in [
        "Lane",
        "Lane_connector",
        "Intersection",
        "Car_park",
        "Walkway",
        "Crosswalk",
        "Lane_polygon",
    ]:
        for element in map_elements.get(element_type, []):
            if element.contains_point(point):
                type_id2name = id2name.get(element_type, {})
                name = type_id2name.get(element.id, element_type+str(element.id))
                return name
        return "None"


def process_lanes(ego_pos: Point2D, ego_yaw: float, lane_list: list, map_limits: Tuple[float,float,float,float]):
    """Process lane information.

    Processes and organizes lane data into a dict mapping from lane name to lane vector. Each lane vector is a list of
    lane attributes, including:
        - lane number
        - direction
        - relative direction to ego
        - lane width
        - speed limit
        - list of lane anchor points

    Args:
        ego_pos: Ego coordinates in map frame.
        ego_yaw: Ego yaw in map frame.
        lane_list: List of lane map objects to process.
        map_limits: Tuple of limits (x_min, x_max, y_min, y_max) indicating how much around ego to extract.

    Returns:
        tuple: Contains:
            - lane_dict (dict): Dictionary mapping lane name to lane vector.
            - id2name (dict): Dictionary mapping lane IDs to their names.
            - name2id (dict): Dictionary mapping lane names to their IDs.
    """
    # since everything will be transformed to the ego frame, we fix the ego direction
    ego_direction = "Eastwards"
    # create mapping of direction to sort config (index, reverse)
    sort_cfg_dict = {
        "Eastwards": (1, False),
        "Southwards": (0, False),
        "Westwards": (1, True),
        "Northwards": (0, True),
    }
    lane_dict = {
        "parallel_same": [],
        "parallel_opposite": [],
        "perpendicular_upstream": [],
        "perpendicular_downstream": [],
        "unknown": [],
    }

    # Process each lane object in the provided list of lane map objects
    for lane in lane_list:

        lane_anchors, lane_direction = process_lane_points(ego_pos, ego_yaw, lane.baseline_path.discrete_path[::20], map_limits)
        if not lane_anchors:
            continue
        relative_direction_to_ego = determine_lane_relative_direction(lane_direction, ego_direction)
        lane_width = find_lane_width(lane)
        sort_idx, reverse = sort_cfg_dict.get(lane_direction, (0, False))
        lane_dict[relative_direction_to_ego].append(
            (
                lane_anchors[0][sort_idx],
                reverse,
                [
                    lane.id,
                    lane_direction,
                    relative_direction_to_ego,
                    lane_width, 
                    round(lane.speed_limit_mps, 1) if lane.speed_limit_mps else "Unknown",
                    lane_anchors,
                ]
            )
        )

    # Sort the lanes based on their relative direction to the ego vehicle
    lane_vec_list = []
    for rel_dir in ["parallel_same", "parallel_opposite", "perpendicular_upstream", "perpendicular_downstream", "unknown"]:
        if lane_dict[rel_dir]:
            reverse = lane_dict[rel_dir][0][1]
            lane_vec_list += sorted(lane_dict[rel_dir], key=lambda x: x[0], reverse=reverse)
    
    # Give each lane a unique name and build mappings between name and ID
    lane_dict = {}
    id2name = {}
    name2id = {}
    for idx, lane in enumerate(lane_vec_list):
        lane_vec = lane[2]
        lane_id = lane_vec[0]
        lane_name = f"Lane{idx}"
        lane_vec[0] = idx
        lane_dict[lane_name] = lane_vec
        id2name[lane_id] = lane_name
        name2id[lane_name] = lane_id

    return lane_dict, id2name, name2id


def process_lane_connectors(
    ego_pos: Point2D, 
    ego_yaw: float, 
    lane_connector_list: list, 
    map_limits: Tuple[float,float,float,float], 
    lane_id2name: Dict[str, str], 
    traffic_lights: list,
    ):
    """Process lane connector information.

    Processes and organizes lane connector data into a dict mapping from lane connector name to lane connector vector. Each
    lane connector vector is a list of lane connector attributes, including:
        - incoming lane
        - outgoing lane
        - traffic light state
        - turn type
        - speed limit
        - list of lane anchor points

    Args:
        ego_pos: Ego coordinates in map frame.
        ego_yaw: Ego yaw in map frame.
        lane_connector_list: List of lane connector map objects to process.
        map_limits: Tuple of limits (x_min, x_max, y_min, y_max) indicating how much around ego to extract.
        lane_id2name: Dictionary mapping lane IDs to their names.
        traffic_lights: List of traffic light status objects.

    Returns:
        tuple: Contains:
            - lane_connector_dict (dict): Dictionary mapping lane connector name to lane connector vector.
            - id2name (dict): Dictionary mapping lane connector IDs to their names.
            - name2id (dict): Dictionary mapping lane connector names to their IDs.    
    """
    traffic_light_states_map = {
        TrafficLightStatusType.GREEN: "Green",
        TrafficLightStatusType.YELLOW: "Yellow",
        TrafficLightStatusType.RED: "Red",
        TrafficLightStatusType.UNKNOWN: "Unknown",
    }
    traffic_light_states = {light.lane_connector_id: traffic_light_states_map[light.status] for light in traffic_lights}

    lane_connector_dict = {}
    id2name = {}
    name2id = {}
    for lane_connector in lane_connector_list:
        # Validate that there is only one incoming and one outgoing edge
        if len(lane_connector.incoming_edges) > 1 or len(lane_connector.outgoing_edges) > 1:
            raise ValueError("Expect only one incoming and one outgoing lane, " + f"but got {len(lane_connector.incoming_edges)} incomming and {len(lane_connector.outgoing_edges)} outgoing.")
        incoming_lane = lane_id2name.get(lane_connector.incoming_edges[0].id, "Lane_out_of_map_area")
        outgoing_lane = lane_id2name.get(lane_connector.outgoing_edges[0].id, "Lane_out_of_map_area")
        # Skip processing if both incoming and outgoing lanes are out of the map area
        if incoming_lane == "Lane_out_of_map_area" and outgoing_lane == "Lane_out_of_map_area":
            continue
        lane_connector_name = f"{incoming_lane}_to_{outgoing_lane}_Connector"

        stride = 10 if len(lane_connector.baseline_path.discrete_path) > 50 else 5
        lane_anchors, _ = process_lane_points(ego_pos, ego_yaw, lane_connector.baseline_path.discrete_path[::stride], map_limits)
        # Skip processing if no lane anchors within the area
        if not lane_anchors:
            continue
        turn_type = determine_turn_type(lane_anchors[0][2], lane_anchors[-1][2])

        id2name[lane_connector.id] = lane_connector_name
        name2id[lane_connector_name] = lane_connector.id
        lane_connector_dict[lane_connector_name] = [
            incoming_lane, 
            outgoing_lane, 
            traffic_light_states.get(lane_connector.id, "Unknown"), 
            turn_type, 
            round(lane_connector.speed_limit_mps, 1) if lane_connector.speed_limit_mps else "Unknown", 
            lane_anchors
        ]
    return lane_connector_dict, id2name, name2id


def process_lane_points(ego_pos: Point2D, ego_yaw: float, lane_points: list, map_limits: Tuple[float,float,float,float]):
    """Process lane centerline points.

    Transforms lane centerline points into the ego vehicle's frame of reference and filters out points that are outside
    the specified map area limits. Determines the lane travel direction based on the lane's heading.

    Args:
        ego_pos: Ego vehicle position.
        ego_yaw: Ego vehicle yaw angle.
        lane_points: Lane centerline points.
        map_limits: Tuple of limits (x_min, x_max, y_min, y_max) indicating how much around ego to extract.
    
    Returns:
        tuple: Tuple containing:
            - lane_anchor_list: List of lane anchor points in ego frame.
            - lane_direction: Lane travel direction in ego frame.
    """
    lane_anchor_list = []
    travel_direction_list = []
    for point in lane_points:
        anchor = transform_into_frame(np.array([point.point.x, point.point.y, point.heading]), ego_pos, ego_yaw)
        if (
            anchor[0] >= - map_limits[0] and
            anchor[0] <= map_limits[1] and
            anchor[1] >= - map_limits[2] and
            anchor[1] <= map_limits[3]
        ):
            lane_anchor_list.append((
                round(anchor[0], 1),
                round(anchor[1], 1),
                round(anchor[2], 1),
                ))
            travel_direction_list.append(determine_lane_travel_direction(anchor[2]))

    lane_direction = statistics.mode(travel_direction_list) if travel_direction_list else "Unknown"
    return lane_anchor_list, lane_direction


def determine_lane_travel_direction(radian: float):
    """Determines the travel direction based on the input angle in radians.

    Args:
        radian (float): Angle in radians in range (-pi, pi] representing the lane's direction.

    Returns:
        str: A string representing the cardinal direction:
             - 'Eastwards' for 0° to 45° or 315° to 360°
             - 'Northwards' for 45° to 135°
             - 'Westwards' for 135° to 225°
             - 'Southwards' for 225° to 315°
    """    
    # Convert radians to degrees
    angle = radian * 180 / np.pi

    # Determine the direction based on the angle in degrees
    if abs(angle) <= 45:
        return "Eastwards"
    if abs(angle) >= 135:
        return "Westwards"
    if angle > 0 :
        return "Northwards"
    return "Southwards"


def determine_turn_type(initial_heading: float, final_heading: float):
    """Determine turn type.
    
    Determines the turn type (e.g., straight, left turn, right turn, U-turn) based on heading difference.
    Input headings are expected to be in rad and in the range (-pi, pi].

    Args:
        initial_heading (float): The initial heading in radians.
        final_heading (float): The final heading in radians.

    Returns:
        str: A string representing the turn type. Will be one of: 'Straight', 'Left_turn', 'Right_turn', or 'U_turn'.
    """
    # Calculate heading difference in degrees and normalize it to the range (-180, 180]
    heading_diff = final_heading - initial_heading
    if heading_diff > np.pi:
        heading_diff -= 2 * np.pi
    elif heading_diff <= -np.pi:
        heading_diff += 2 * np.pi
    heading_diff = heading_diff * 180 / np.pi

    # Determine turn type based on heading difference
    if abs(heading_diff) >= 135:
        return "U_turn"
    if heading_diff > 45:
        return "Left_turn"
    if heading_diff < -45:
        return "Right_turn"
    return "Straight"

    
def transform_into_frame(pose: np.ndarray, ego_pos: Point2D, ego_yaw: float):
    """Transforms a pose into the ego vehicle's frame of reference.

    Args:
        pose (np.array): The pose (x, y, yaw) to transform.
        ego_pos (Point2D): The ego vehicle's position.
        ego_yaw (float): The ego vehicle's yaw angle.

    Returns:
        np.array: The transformed pose in the ego vehicle's frame of reference.
    """
    x_centered = pose[0] - ego_pos.x
    y_centered = pose[1] - ego_pos.y
    new_yaw = pose[2] - ego_yaw
    new_yaw = np.arctan2(np.sin(new_yaw), np.cos(new_yaw))  # Normalize yaw to range (-pi, pi]

    new_pose = np.array([
        x_centered * np.cos(ego_yaw) + y_centered * np.sin(ego_yaw),
        -x_centered * np.sin(ego_yaw) + y_centered * np.cos(ego_yaw),
        new_yaw
    ])
    return new_pose


def determine_lane_relative_direction(lane_direction, ref_direction):
    """Determines the relative lane direction.

    Determines the relative direction of a lane with respect to a referece direction, where direction is one of:
    "Southwards", "Northwards", "Westwards", "Eastwards".

    Args:
        lane_direction (str): Direction of the lane.
        ref_direction (str): Reference direction.

    Returns:
        str: A string representing the relative orientation:
             - 'parallel_same' for lanes in the same direction as the reference
             - 'parallel_opposite' for lanes in the opposite direction
             - 'perpendicular_downstream' for lanes perpendicular and downstream
             - 'perpendicular_upstream' for lanes perpendicular and upstream
             - `unknown` for unknown relative orientation
    """
    direction_to_angle = {
        "Southwards": 270,
        "Northwards": 90,
        "Westwards": 180,
        "Eastwards": 0
    }
    # Calculate the approximate angle difference between ego and lane directions
    approx_lane_angle = direction_to_angle.get(lane_direction, None)
    approx_ref_angle = direction_to_angle.get(ref_direction, None)
    diff = approx_ref_angle - approx_lane_angle

    # Determine relative direction based on angle difference
    if abs(diff) == 0:
        return 'parallel_same'
    if abs(diff) == 180:
        return 'parallel_opposite'
    if diff == 90 or diff == -270:
        return 'perpendicular_downstream'
    if diff == -90 or diff == 270:
        return 'perpendicular_upstream'
    return "unknown"


def find_lane_width(lane):
    """Estimate lane width.

    Estimate width of a lane by finding the shortest distance between points on the left and right boundaries.

    Args:
        lane: nuPlan lane object.

    Returns:
        float: The estimated width of the lane, as the smallest distance between the left and right boundaries.
    """
    
    min_sq_dist = float('inf')  # Initialize minimum distance with a large value
    left_boundary = lane.left_boundary.discrete_path
    right_boundary = lane.right_boundary.discrete_path
    # if left_boundary is too long, reduce the number of points to speed up the process
    if len(left_boundary) >  10:
        left_boundary = left_boundary[::10]
    
    # find the minimum distance between left and right boundaries as the estimated lane width
    for left_point in left_boundary:
        for right_point in right_boundary:
            sq_dist = ((left_point.point.x - right_point.point.x)**2 + (left_point.point.y - right_point.point.y)**2)
            if sq_dist < min_sq_dist:
                min_sq_dist = sq_dist
    
    return math.sqrt(min_sq_dist)
