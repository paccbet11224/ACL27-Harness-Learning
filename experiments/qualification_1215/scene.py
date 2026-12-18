"""
MiniGrid-compatible observation adapter and perception module.

Handles MiniGrid's partially observable gridworld observations,
which include image, direction, and mission text.
"""
from typing import List,Optional,Dict
import numpy as np

_MINIGRID_OBJ_IDX: Dict[int, str] = {
    0: "unseen", 1: "empty", 2: "wall", 3: "floor",
    4: "door", 5: "key", 6: "ball", 7: "box",
    8: "goal", 9: "lava", 10: "agent",
}
_MINIGRID_COLOR_IDX: Dict[int, str] = {
    0: "red", 1: "green", 2: "blue", 3: "purple", 4: "yellow", 5: "grey",
}
_MINIGRID_STATE_IDX: Dict[int, str] = {0: "open", 1: "closed", 2: "locked"}


def babyai_scene_description(
    image: np.ndarray,
    carrying: Optional[str] = None,
) -> List[str]:
    """
    Convert a MiniGrid symbolic observation image into natural-language
    scene descriptions, exactly matching gen_graph() in the BabyAI-Text
    library

    Args:
        image: Symbolic obs array of shape (view_size, view_size, 3).
               Each cell: (object_idx, color_idx, state_idx).
               First dim = x (left/right), second dim = y (depth, 0=farthest).
               Agent is at view_coords (shape[0]//2, shape[1]-1).
        carrying: optional string like "yellow key".

    Returns:
        List of English description strings.
    """
    if image is None or not isinstance(image, np.ndarray) or image.ndim != 3:
        return []

    # Mirrors get_view_coords(agent_pos) in the reference:
    # first dim = x (left/right), second dim = y (depth, 0=farthest front)
    agent_pos_vx = image.shape[0] // 2
    agent_pos_vy = image.shape[1] - 1

    list_textual_descriptions: List[str] = []

    # Carrying
    if carrying:
        list_textual_descriptions.append(f"You carry a {carrying}")

    # Build view_field_dictionary
    view_field_dictionary: Dict[int, Dict[int, np.ndarray]] = {}
    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            if image[i][j][0] != 0 and image[i][j][0] != 1 and image[i][j][0] != 2:
                if i not in view_field_dictionary:
                    view_field_dictionary[i] = {}
                view_field_dictionary[i][j] = image[i][j]

    # Wall in front
    j = agent_pos_vy - 1
    object_seen = False
    while j >= 0 and not object_seen:
        if image[agent_pos_vx][j][0] != 0 and image[agent_pos_vx][j][0] != 1:
            if image[agent_pos_vx][j][0] == 2:
                dist = agent_pos_vy - j
                list_textual_descriptions.append(
                    f"You see a wall {dist} step{'s' if dist > 1 else ''} forward"
                )
            object_seen = True
        j -= 1

    # Wall to the left
    i = agent_pos_vx - 1
    object_seen = False
    while i >= 0 and not object_seen:
        if image[i][agent_pos_vy][0] != 0 and image[i][agent_pos_vy][0] != 1:
            if image[i][agent_pos_vy][0] == 2:
                dist = agent_pos_vx - i
                list_textual_descriptions.append(
                    f"You see a wall {dist} step{'s' if dist > 1 else ''} left"
                )
            object_seen = True
        i -= 1

    # Wall to the right
    i = agent_pos_vx + 1
    object_seen = False
    while i < image.shape[0] and not object_seen:
        if image[i][agent_pos_vy][0] != 0 and image[i][agent_pos_vy][0] != 1:
            if image[i][agent_pos_vy][0] == 2:
                dist = i - agent_pos_vx
                list_textual_descriptions.append(
                    f"You see a wall {dist} step{'s' if dist > 1 else ''} right"
                )
            object_seen = True
        i += 1

    # Describe each visible non-wall object
    for i in view_field_dictionary.keys():
        for j in view_field_dictionary[i].keys():
            if i != agent_pos_vx or j != agent_pos_vy:
                obj = view_field_dictionary[i][j]
                obj_idx   = int(obj[0])
                color_idx = int(obj[1])
                state_idx = int(obj[2])

                obj_name   = _MINIGRID_OBJ_IDX.get(obj_idx,   "unknown")
                color_name = _MINIGRID_COLOR_IDX.get(color_idx, "unknown")
                state_name = _MINIGRID_STATE_IDX.get(state_idx, "open")

                # Relative position
                relative_position: Dict[str, tuple] = {}
                if i - agent_pos_vx > 0:
                    relative_position["x_axis"] = ("right", i - agent_pos_vx)
                elif i - agent_pos_vx == 0:
                    relative_position["x_axis"] = ("face", 0)
                else:
                    relative_position["x_axis"] = ("left", agent_pos_vx - i)

                if agent_pos_vy - j > 0:
                    relative_position["y_axis"] = ("forward", agent_pos_vy - j)
                elif agent_pos_vy - j == 0:
                    relative_position["y_axis"] = ("forward", 0)

                distances: List[tuple] = []
                if relative_position["x_axis"][0] == "face":
                    distances.append((relative_position["y_axis"][1], relative_position["y_axis"][0]))
                elif relative_position["y_axis"][1] == 0:
                    distances.append((relative_position["x_axis"][1], relative_position["x_axis"][0]))
                else:
                    distances.append((relative_position["x_axis"][1], relative_position["x_axis"][0]))
                    distances.append((relative_position["y_axis"][1], relative_position["y_axis"][0]))

                description = ""
                if obj_idx != 4:  # not a door
                    description = f"You see a {color_name} {obj_name} "
                else:
                    description = f"You see a {state_name} {color_name} {obj_name} "

                for _i, _distance in enumerate(distances):
                    if _i > 0:
                        description += " and "
                    description += f"{_distance[0]} step{'s' if _distance[0] > 1 else ''} {_distance[1]}"

                list_textual_descriptions.append(description)

    return list_textual_descriptions


