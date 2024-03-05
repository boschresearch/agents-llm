# AGENTS-LLM: Augmentative GENeration of Challenging Traffic Scenarios with an Agentic LLM Framework
# Copyright (c) 2025 Robert Bosch GmbH
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Launch script for running the scenario augmentation framework"""
import json
import logging
import os
import pathlib
from datetime import datetime

import hydra

from dotenv import load_dotenv, find_dotenv

from agents_llm.scenario_utils import get_scenario_from_nuplan


load_dotenv(find_dotenv())


@hydra.main(config_path=os.path.join(pathlib.Path(__file__).parent.parent, "configs"), config_name="one_time_modifier")
def main(cfg) -> None:
    """Launch the scenario augmentation framework."""

    # Initialize the scenario augmentation framework
    scenario_augmentation = hydra.utils.instantiate(cfg.framework)
    work_dir = scenario_augmentation.work_dir

    log_file = os.path.join(work_dir, "augmentation_log_" + datetime.now().strftime("%Y_%m_%d_%H_%M_%S") + ".log")
    logging.basicConfig(filename=log_file, level=logging.INFO)
    logger = logging.getLogger(__name__)

    # execute augmentation for each scenario
    for _, scenario_info in cfg.inputs.scenarios.items():
        token = scenario_info.token
        modification_id = scenario_info.id
        user_instruction_template = scenario_info.instruction
        user_instruction_fill_values = scenario_info.args
        map_limits = scenario_info.get("map_limits", (20, 80, 50, 50))  # Default map limits if not specified

        logdb_file = cfg.logdb_map[token]
        scenario_id = f"{token}_{modification_id}"
        logger.info(f"Processing scenario {scenario_id}")
        
        # prepare inputs
        scenario = get_scenario_from_nuplan(token, logdb_file, map_limits=map_limits)
        user_instructions = user_instruction_template.format(**user_instruction_fill_values)
        file_name = os.path.join(work_dir, scenario_id + ".json")
        with open(file_name, "w") as f:
            json.dump({"initial_scenario": scenario, "user_instructions": user_instructions}, f)
        
        # run scenario augmentation
        scenario_augmentation.run(scenario_id)

    logger.info(f"Finished. Results saved in {work_dir}")

if __name__ == "__main__":
    main()