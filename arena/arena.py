# Copyright (c) 2025 Robert Bosch GmbH
# SPDX-License-Identifier: AGPL-3.0

"""Serve the scenario comparison arena.

Usage:
    python arena/arena.py --result_dir="experiments/human_eval" --category_config="experiments/categories.json" --model_config="experiments/models.json" --models human_expert llm_exp1_a_v0_gpt-4o-2024-05-13 llm_exp1_a_v0_llama3_70b-it_8k_bosch_llm

"""

import argparse
import os
import json
import re

from copy import deepcopy
from dataclasses import dataclass, asdict
from enum import Enum

import numpy as np
import gradio as gr

IMG_HEIGHT = 480

# define placeholder content
full_prompt_placeholder = """
Enter a user name and click "Start" to begin the evaluation. 

Recommended format: `name_date`.

Once you start, this place will display the full user prompt used to generate the two model outputs shown below.
"""

category_label_placeholder = """
### Enter a user name and click "Start" to begin the evaluation. Recommended format: `name_date`.
Once you start, this place will display a summary task description.
"""

base_dir = os.path.dirname(os.path.realpath(__file__))
original_item_placeholder = os.path.join(
    base_dir, "assets", "original_item_placeholder.png"
)
item_a_placeholder = os.path.join(base_dir, "assets", "item_a_placeholder.png")
item_b_placeholder = os.path.join(base_dir, "assets", "item_b_placeholder.png")


class MatchResult(Enum):
    AWins = "a wins"
    Tie = "tie"
    BWins = "b wins"


@dataclass
class Match:
    model_a: str
    item_a: str
    model_b: str
    item_b: str
    category_label: str
    full_prompt: str
    original_item: str
    result: str | None


@dataclass
class UserState:
    user: str | None
    dir: str
    match_idx: int
    matches: list[Match]


def full_prompt_lookup(item_a: str, item_b: str) -> str:
    """Lookup full prompt for a given category and model pair.

    Extract user instructions from the json files accompanying the model outputs.
    TODO: allow displaying prompt for each model separately.

    Args:
        item_a (str): Path to item A.
        item_b (str): Path to item B

    Returns:
        str: Full prompt.
    """
    # look for json files corresponding to item_a and item_b
    json_path = item_a.replace(".png", ".json")
    if not os.path.exists(json_path):
        json_path = item_b.replace(".png", ".json")
    if not os.path.exists(json_path):
        return "no prompt found"

    # read `modifier_input_1` field from json file, and look for `User Instructions:` substring
    with open(json_path, "r") as f:
        data = json.load(f)
    
    modifier_input_1 = data.get("modifier_input_1", None)
    if modifier_input_1 is None:
        modifier_input_1 = data.get("modifier_input_1st", None)
    if modifier_input_1 is None:
        return "no prompt found"

    search_result = re.search("User Instructions(?s:.)*Output", modifier_input_1)
    if search_result is not None:
        return search_result.group(0)[:-6]
    search_result = re.search("User Instructions(?s:.)*\n", modifier_input_1)
    if search_result is not None:
        return search_result.group(0)
    return "no prompt found"


def create_pairings(models: list[str]) -> list[tuple[str, str]]:
    """Create all possible pairings of models.

    Args:
        models (list[str]): List of model names or pairs of two models seperated by comma.

    Returns:
        list[tuple[str, str]]: List of all possible pairings of models.
    """
    if not models:
        raise ValueError("At least two models or one pair are required for comparison.")

    if "," not in models[0]:
        assert len(models) >= 2, "At least two models are required for comparison."
        assert all(["," not in model for model in models]), "Input must be either list of model names, or a list of model pairs seperated by comma."
        # create list of all possible pairings
        pairings = []
        for idx1 in range(len(models)):
            for idx2 in range(idx1 + 1, len(models)):
                pairings.append((models[idx1], models[idx2]))
        return pairings
    
    if "," in models[0]:
        assert all([pair.count(",") == 1 for pair in models]), "Input must be either list of model names, or a list of model pairs seperated by comma."
        return [tuple(pair.split(",")) for pair in models]
    
    raise ValueError("Input must be either list of model names, or a list of model pairs seperated by comma.")


def build_eval_config(
    result_dir: str, category_config: str, model_config: str, pairings: list[tuple[str, str]], skip_missing_items: bool
) -> UserState:
    """Build evaluation config.

    Args:
        result_dir (str): Path to directory where evaluation results will be saved.
        category_config (str): Path to JSON file containing category configs.
        model_config (str): Path to JSON file containing model configs.
        pairings (list[tuple[str, str]]): List of tuples of two models to compare.
        skip_missing_items (bool): Skip items that are missing in the model output directories.

    Returns:
        dict: evaluation config.
    """
    if not os.path.exists(result_dir):
        os.makedirs(result_dir)

    with open(category_config, "r") as f:
        cat_cfg = json.load(f)

    with open(model_config, "r") as f:
        model_cfg = json.load(f)

    cat_root = os.path.dirname(category_config)
    model_root = os.path.dirname(model_config)

    # create a list of matches for all model pairs and all category items
    matches = []
    for model_key_1, model_key_2 in pairings:
        model1 = model_cfg[model_key_1]
        model_a = model1["label"]
        model_dir_a = os.path.join(model_root, model1["dir"])
        model2 = model_cfg[model_key_2]
        model_b = model2["label"]
        model_dir_b = os.path.join(model_root, model2["dir"])
        for cat_key, cat_info in cat_cfg.items():
            # cat_info["dir"] is relative to cat_root
            cat_dir = os.path.join(cat_root, cat_info["dir"])
            cat_label = cat_info["label"]
            for item in cat_info["items"]:
                # item is filename with extension
                item_path = os.path.join(cat_dir, item)
                assert os.path.exists(
                    item_path
                ), f"Original item `{item_path}` does not exist."
                # convention: model directory contains category subdirectories,
                # which in turn contains model output for each item in the category
                item_a = os.path.join(model_dir_a, cat_key, item)
                if not os.path.exists(item_a):
                    if skip_missing_items:
                        continue
                    raise ValueError(f"Item_a `{item_a}` does not exist.")
                item_b = os.path.join(model_dir_b, cat_key, item)
                if not os.path.exists(item_b):
                    if skip_missing_items:
                        continue
                    raise ValueError(f"Item_b `{item_b}` does not exist.")
                full_prompt = full_prompt_lookup(item_a, item_b)
                matches.append(
                    Match(
                        model_a=model_a,
                        item_a=item_a,
                        model_b=model_b,
                        item_b=item_b,
                        category_label=cat_label,
                        full_prompt=full_prompt,
                        original_item=item_path,
                        result=None,
                    )
                )

    # create default state. Each new instance needs to update user and dir, and shuffle matches
    default_state = UserState(
        user=None,
        dir=result_dir,
        match_idx=0,
        matches=matches,
    )
    return default_state


def ui_elements_content(current_state_dict: dict, system_state: str) -> tuple[str]:
    """Generate updated content of UI elements given current state.

    Args:
        current_state_dict: Current user state as dict.
        system_state: Current system state.

    Returns:
        Tuple containing updated content for UI elements:
            system state, label, full_prompt, item_a, item_b, original_item, state_str
    """
    match_idx = current_state_dict["match_idx"]
    num_matches = len(current_state_dict["matches"])
    user_str = current_state_dict["user"]
    progress_str = f"{match_idx}/{num_matches}"
    if (user_str is not None) and (match_idx < num_matches):
        matches = current_state_dict["matches"]
        label = "### " + matches[match_idx]["category_label"]
        full_prompt = matches[match_idx]["full_prompt"]
        item_a = matches[match_idx]["item_a"]
        item_b = matches[match_idx]["item_b"]
        original_item = matches[match_idx]["original_item"]
    else:
        label = category_label_placeholder
        full_prompt = full_prompt_placeholder
        item_a = item_a_placeholder
        item_b = item_b_placeholder
        original_item = original_item_placeholder
        if user_str is None:
            user_str = "-"
        if match_idx >= num_matches:
            system_state = "finished"

    return (
        system_state,
        label,
        full_prompt,
        item_a,
        item_b,
        original_item,
        f"State: {system_state} | User: {user_str} | Progress: {progress_str}",
    )


def save_user_state(user_state_dict: dict):
    """Save user state to disk as JSON.

    Save user state to a temporary file, when saving is successful, replace the original file.
    """
    file_name = os.path.join(user_state_dict["dir"], "state.json")
    tmp_file = os.path.join(
        user_state_dict["dir"], f"state_{user_state_dict['match_idx']}.json"
    )
    with open(tmp_file, "w") as f:
        json.dump(user_state_dict, f)
    os.replace(tmp_file, file_name)


def randomize_and_transform_matches(current_state: UserState) -> dict:
    """Randomize state.

    Randomize state by shuffling order of matches and randomly flip `a` and `b`.
    Transform user state into dict format to enable saving to json.

    Args:
        current_state (UserState): Current user state. Will be modified in place.

    Returns:
        dict: Updated user state with randomized order of matches in dict format.
    """
    np.random.shuffle(current_state.matches)
    flip_sides = np.random.choice([True, False], len(current_state.matches))
    for idx, flip in enumerate(flip_sides):
        if flip:
            current_state.matches[idx].model_a, current_state.matches[idx].model_b = (
                current_state.matches[idx].model_b,
                current_state.matches[idx].model_a,
            )
            current_state.matches[idx].item_a, current_state.matches[idx].item_b = (
                current_state.matches[idx].item_b,
                current_state.matches[idx].item_a,
            )
    return asdict(current_state)


def start_eval(initial_state: UserState, user: str) -> list[dict | str]:
    """Start evaluation.

    Initialize user state and set up UI elements for evaluation. Create new results directory and save user state.
    If directory already exists, attempt to load previous state and resume evaluation.

    Args:
        initial_state (UserState): Initial state defining the evaluation.
        user (str): User name.

    Returns:
        List containing states and updated content for UI elements:
            user state, system state,  label, full_prompt, item_a, item_b, original_item, state_str
    """
    current_state = deepcopy(initial_state)
    user_dir = os.path.join(current_state.dir, user)
    file_name = os.path.join(user_dir, "state.json")
    if os.path.exists(file_name):
        # attempt to load previous state and resume evaluation
        with open(file_name, "r") as f:
            current_state = UserState(**json.load(f))
        current_state = asdict(current_state)
        system_state = "resumed"
    else:
        # create new results directory
        os.makedirs(user_dir, exist_ok=True)
        current_state.user = user
        current_state.dir = user_dir
        current_state.match_idx = 0
        current_state = randomize_and_transform_matches(current_state)
        save_user_state(current_state)
        system_state = "started"

    system_state, label, full_prompt, item_a, item_b, original_item, state_str = (
        ui_elements_content(current_state, system_state)
    )
    return [
        current_state,
        system_state,
        label,
        full_prompt,
        item_a,
        item_b,
        original_item,
        state_str,
    ]


def process_match(
    current_state_dict: dict, system_state: str, result: MatchResult
) -> list[dict | str]:
    """Process match result and update state.

    Process result of last match, and update state and UI elements.

    Args:
        current_state: Current user state as dict. Will be modified in place.
        system_state: Current system state.
        result: Result of last match.

    Returns:
        List containing states and updated content for UI elements:
            user state, system state,  label, full_prompt, item_a, item_b, original_item, state_str
    """
    if (
        current_state_dict["match_idx"] < len(current_state_dict["matches"])
        and current_state_dict["user"] is not None
    ):
        current_state_dict["matches"][current_state_dict["match_idx"]][
            "result"
        ] = result.value
        current_state_dict["match_idx"] += 1
        save_user_state(current_state_dict)

    system_state, label, full_prompt, item_a, item_b, original_item, state_str = (
        ui_elements_content(current_state_dict, system_state)
    )

    return [
        current_state_dict,
        system_state,
        label,
        full_prompt,
        item_a,
        item_b,
        original_item,
        state_str,
    ]


def build_arena_ui(default_state: UserState) -> gr.Blocks:
    """Make arena UI.

    Create arena UI elements, event listeners and load placeholder content.

    Args:
        default_state (UserState): Default state defining the evaluation.

    Returns:
        gr.Blocks: Arena UI.
    """
    # create UI elements
    with gr.Blocks(theme=gr.themes.Default(text_size=gr.themes.sizes.text_lg)) as demo:
        initial_state_read_only = gr.State(default_state)  # read only
        user_state = gr.State(default_state)
        system_state = gr.State("initialized")
        with gr.Row():
            user_tb = gr.Textbox(label="user name", placeholder="Enter name", scale=2)
            user_btn = gr.Button(value="Start", interactive=True, scale=1)
        original_item_img = gr.Image(
            value=original_item_placeholder,
            height=IMG_HEIGHT,
            label="original",
            elem_id="original_scenario",
        )
        category_label_md = gr.Markdown(category_label_placeholder, elem_id="summary")
        with gr.Accordion(f"🔍 Expand to see full user prompt.", open=False):
            full_prompt_md = gr.Markdown(full_prompt_placeholder, elem_id="full_prompt")
        with gr.Row():
            with gr.Column():
                item_a_img = gr.Image(
                    value=item_a_placeholder,
                    height=IMG_HEIGHT,
                    label="model A",
                    elem_id="original_scenario",
                )
            with gr.Column():
                item_b_img = gr.Image(
                    value=item_b_placeholder,
                    height=IMG_HEIGHT,
                    label="model B",
                    elem_id="original_scenario",
                )
        with gr.Row():
            leftvote_btn = gr.Button(
                value="👈  A is better", visible=True, interactive=True
            )
            tie_btn = gr.Button(value="🤝  Tie", visible=True, interactive=True)
            rightvote_btn = gr.Button(
                value="👉  B is better", visible=True, interactive=True
            )
        status_tb = gr.Textbox(
            label="status",
            placeholder="State: initialized | User: - | Progress: - ",
            scale=1,
            interactive=False,
        )

        # register listeners
        any_update_list = [
            user_state,
            system_state,
            category_label_md,
            full_prompt_md,
            item_a_img,
            item_b_img,
            original_item_img,
            status_tb,
        ]
        match_input = [user_state, system_state]
        # create event handlers
        user_btn.click(
            fn=start_eval,
            inputs=[initial_state_read_only, user_tb],
            outputs=any_update_list,
        )
        leftvote_btn.click(
            fn=lambda user_state, system_state: process_match(
                user_state, system_state, MatchResult.AWins
            ),
            inputs=match_input,
            outputs=any_update_list,
        )
        tie_btn.click(
            fn=lambda user_state, system_state: process_match(
                user_state, system_state, MatchResult.Tie
            ),
            inputs=match_input,
            outputs=any_update_list,
        )
        rightvote_btn.click(
            fn=lambda user_state, system_state: process_match(
                user_state, system_state, MatchResult.BWins
            ),
            inputs=match_input,
            outputs=any_update_list,
        )

    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--result_dir", type=str, default=None, help="<Required> result directory"
    )
    parser.add_argument(
        "--category_config", type=str, default=None, help="<Required> category config"
    )
    parser.add_argument(
        "--model_config", type=str, default=None, help="<Required> model config"
    )
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=None,
        help="<Required> list of at least two models",
    )
    parser.add_argument(
        "--host", type=str, default="0.0.0.0", help="Host for serving the UI"
    )
    parser.add_argument(
        "--port", type=int, default=8888, help="Port for serving the UI"
    )
    parser.add_argument(
        "--skip_missing_items", type=bool, default=False, help="Skip items that are missing instead of raising an error",
    )

    args = parser.parse_args()

    print("---- arguments ----")
    print(args.result_dir)
    print(args.category_config)
    print(args.model_config)
    print(args.models)
    print(args.host)
    print(args.port)
    print(args.skip_missing_items)

    pairings = [args.models] if isinstance(args.models, str) else args.models
    pairings = create_pairings(pairings)
    print("---- pairings ----")
    print(pairings)

    default_state = build_eval_config(
        args.result_dir, args.category_config, args.model_config, pairings, args.skip_missing_items
    )

    demo = build_arena_ui(default_state)
    demo.launch(server_name=args.host, server_port=args.port)
