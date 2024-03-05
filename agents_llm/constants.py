# Copyright (c) 2025 Robert Bosch GmbH
# SPDX-License-Identifier: AGPL-3.0

"""definition of constants"""

# Colors for agents
AGENT_COLORS = {
    'EGO_VEHICLE': (227/255, 140/255, 71/255),  # Ego vehicle color
    'MODIFIED_AGENTS': (105/255, 156/255, 219/255),  # Modified agents color
    'EXISTING_AGENTS': (89/255, 168/255, 156/255),  # Existing or unmodified agents color
}

# Colors for lanes and lane connectors
LANE_COLORS = {
    'ego_lane': 'black',  # Ego lane color
    'parallel_same': 'black',  # Same direction lanes color
    'parallel_opposite': 'black',  # Opposite direction lanes color
    'perpendicular_upstream': 'black',  # Perpendicular upstream lanes color
    'perpendicular_downstream': 'black',  # Perpendicular downstream lanes color
    'lane_connector': 'black'  # Lane connectors color
}

# Colors for map objects
MAP_OBJECT_COLORS = {
    'Walkway': 'olive',  # Color for walkways
    'Crosswalk': 'lightgrey',  # Color for crosswalks
    'Carpark': 'lightcoral',  # Color for carpark areas
    'Drivable': 'lightgrey'  # Color for drivable areas
}



# COLOR_MAP = [
#     (227, 140, 71),  # orange
#     # (240, 197, 113),  # orange-yellow
#     (255, 253, 114),  # yellow
#     (89, 168, 156),  # green
#     (105, 156, 219),  # blue
#     (0, 0, 139),  # dark blue
#     (165, 89, 170),  # purple
#     (206, 206, 206),  # gray
#     (0, 0, 0),  # black
# ]




SCENARIO_MODIFIER_PREFIX = """
Input:
- Input_Directional_Information: The x and y coordinates' origin is ego vehicle position. X increases towards the right (east), and Y increases towards the top (north). The positive-x axis is towards eastwards, positive-y axis is towards northwards, negative-x axis is towards westwards, and negative-y axis is towards southwards.
- Input_vectors:

"""

SCENARIO_MODIFIER_SUFFIX = """

Output:

"""


