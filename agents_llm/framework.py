# Copyright (c) 2025 Robert Bosch GmbH
# SPDX-License-Identifier: AGPL-3.0

"""Classes implementing scenario augmentation framework"""

import json
import os
import logging
from typing import Dict

from dotenv import load_dotenv, find_dotenv


from agents_llm.agents import LLMAgent, extract_modified_scenario_vectors
from agents_llm.constants import SCENARIO_MODIFIER_PREFIX, SCENARIO_MODIFIER_SUFFIX

load_dotenv(find_dotenv())

logger = logging.getLogger(__name__)


class ScenarioAugmentation():
    """Class for executing scenario augmentation framework.
    
    Args:
        llm_id (str): Identifier for the large language model to use.
        variant_id (str): Identifier for the scenario modification variant.
    """
    def __init__(self, llm_id: str, base_work_dir: str, variant: str):
        self._llm_id = llm_id
        self._variant = variant
        self._work_dir = os.path.join(base_work_dir, llm_id + '_' + self.variant)
        if not os.path.isdir(self._work_dir):
            os.makedirs(self._work_dir)
        self._agents = self._make_agents()

    @property
    def variant(self) -> str:
        """Variant of framework."""
        return self._variant

    def _make_agents(self) -> Dict[str, LLMAgent]:
        """Make agents for scenario augmentation."""
        raise NotImplementedError
    
    def _run_agents(initial_scenario: str, user_instructions: str) -> Dict[str, str]:
        """Run agents to modifiy scenario."""
        raise NotImplementedError

    def run(self, scenario_id: str):
        """Run scenario augmentation framework."""
        # prepare input
        file_path = os.path.join(self._work_dir, scenario_id + '.json')
        with open(file_path, 'r') as f:
            data = json.load(f)
        
        result = self._run_agents(initial_scenario=data["initial_scenario"], user_instructions=data["user_instructions"])
        
        modified_vectors = extract_modified_scenario_vectors(result["modifier_output"])
        # todo: errror handling if modified_vectors is None

        with open(file_path, "w") as f:
            json.dump(
                {
                    "initial_scenario": data["initial_scenario"],
                    "user_instructions": data["user_instructions"], 
                    **result,
                    "modified_vectors": modified_vectors,
                },
                f
            )

    @property
    def work_dir(self) -> str:
        """Path to the working directory."""
        return self._work_dir


class OneTimeModifier(ScenarioAugmentation):
    """A class implementing the one time modifier variant."""

    def __init__(self, llm_id: str, base_work_dir: str):
        """Initialize One Time Modifier Variant"""
        super().__init__(llm_id=llm_id, base_work_dir=base_work_dir, variant="one_time_modifier")
    
    def _make_agents(self) -> Dict[str, LLMAgent]:
        """Make agents for scenario augmentation."""
        return {"scenario_modifier_agent": LLMAgent(llm_id=self._llm_id, role="scenario_modifier")}

    def _run_agents(self, initial_scenario: str, user_instructions: str) -> Dict[str, str]:
        """Run agents to modifiy scenario."""     

        modifier_input = SCENARIO_MODIFIER_PREFIX + '\n' + initial_scenario + '\n' + user_instructions + '\n' + SCENARIO_MODIFIER_SUFFIX
        modifier_output = self._agents["scenario_modifier_agent"].run(modifier_input)

        return {
            "modifier_input": modifier_input,
            "modifier_output": modifier_output["output"],
        }

