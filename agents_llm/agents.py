# Copyright (c) 2025 Robert Bosch GmbH
# SPDX-License-Identifier: AGPL-3.0

"""LLM agents modules."""

import logging
import json
import os
import pathlib
import re
import time
from typing import Dict, Optional

from dotenv import load_dotenv, find_dotenv

from azure.identity import get_bearer_token_provider, DefaultAzureCredential
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.tools import tool
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.agents import create_openai_tools_agent, AgentExecutor
from langchain_openai import ChatOpenAI, AzureChatOpenAI

load_dotenv(find_dotenv())

PROMPT_DIR = os.path.join(pathlib.Path(__file__).parent.parent, "prompts")

logger = logging.getLogger(__name__)


@tool
def identity_function(input: int) -> int:
    """A placeholder function for variants without tool use."""
    return input


def extract_modified_scenario_vectors(modified_scenario: str) -> Optional[Dict[str, list]]:
    """Extract and format the modified scenario vectors.

    Extract the modified scenario vectors from the LLM output and converts it to JSON format.

    Args:
        modified_scenario (str): The LLM output containing the modified scenario vectors.
    
    Returns:
        Dict[str, list]: The modified scenario vectors in JSON format.
    """
    modified_vectors = re.compile(r'Modified_Vectors.*?(\{.*?\})', re.DOTALL | re.IGNORECASE)
    matches = modified_vectors.findall(modified_scenario)

    if not matches:
        modified_vectors = re.compile(r'Modified Vectors.*?(\{.*?\})', re.DOTALL | re.IGNORECASE)
        matches = modified_vectors.findall(modified_scenario)
        if not matches:
            # raise ValueError("Modified agents not found in output")
            logger.error("Modified agents not found in output")
            logger.error(f"Problematic input: {match}")
            return None        

    match = matches[-1].strip()
    match = match.replace("'", '"').replace('\n', '').replace('\t', '').replace('\r', '').replace("{{", "{").replace("}}", "}")

    # Replace mathematical expressions with their evaluated values
    match = match.replace("cos(", "math.cos(").replace("sin(", "math.sin(")
    match = eval(match)
    match = str(match).replace("'", '"')

    try:
        json_obj = json.loads(match)
        for key, value in json_obj.items():
            json_obj[key] = [float(v) if isinstance(v, str) and v.replace('.', '', 1).isdigit() else v for v in value]

        modified_agent_vectors = json_obj
        # logger.info(f"\nExtracted modified agent vectors: {modified_agent_vectors}\n")
        return modified_agent_vectors
    except json.JSONDecodeError as e:
        logger.error(f"JSON decode error: {e}")
        logger.error(f"Problematic input: {match}")
        # raise ValueError("Failed to decode JSON from the 'Modified_Vectors' section.")
    
    return None
 

def llm_factory(llm_id: str):
    """Factory function for LLMs."""
    
    # Set up and initialize the chosen LLM model
    if "gpt" in llm_id.lower():

        # Define token provider using Azure credential strategy
        token_provider = get_bearer_token_provider(
            DefaultAzureCredential(exclude_managed_identity_credential=True),
            "https://cognitiveservices.azure.com/.default"
        )

        # LLM configuration for Azure GPT-4o model
        return AzureChatOpenAI(
            temperature=0.0001,
            deployment_name=llm_id,
            model_name=llm_id,
            azure_ad_token_provider=token_provider,
            top_p=0.5,
            tool_choice='none',
            streaming=False,
            max_tokens=4096
        )

    if llm_id == "Llama-3.1-70B":
        model = "meta-llama/Meta-Llama-3.1-70B-Instruct"
        return ChatOpenAI(
            temperature=0.0001,
            model_name=model,
            top_p=0.5,
            streaming=False,
            max_tokens=16000,
            default_headers={
                "api-key": os.getenv("OPENAI_API_KEY")
            },
        )
    
    raise ValueError(f"Unsupported LLM: {llm_id}. Supported IDs are: 'GPT41-mini', 'Llama-3.1-70B'.")


class LLMAgent():
    """Class for the scenario modifier agent."""

    def __init__(self, llm_id: str, role: str, wait: float = 90) -> None:
        """Initialize the LLM agent."""
        self.llm_id = llm_id
        self.role = role
        self.wait = wait
        self._last_run = time.time() - wait - 1 # Ensure the first run is not blocked by the wait time
        system_prompt_path = os.path.join(PROMPT_DIR, role + ".txt")
        if not os.path.isfile(system_prompt_path):
            raise FileNotFoundError(f"System prompt file not found: {system_prompt_path}")
        with open(system_prompt_path, "r") as f:
            system_prompt = f.read()

        self.llm = llm_factory(llm_id)
        self.tools = [identity_function]  # todo: implement actual tool and select depending on role

        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", f"Task Instructions:\n {system_prompt}\n"),
                MessagesPlaceholder(variable_name="chat_history"),
                ("human", "{input}"),
                MessagesPlaceholder(variable_name="agent_scratchpad"),
            ]
        )
        prompt.input_variables = ['input', 'chat_history', 'intermediate_steps', 'agent_scratchpad']
        agent = create_openai_tools_agent(self.llm, self.tools, prompt)
        agent_executor = AgentExecutor(agent=agent, tools=self.tools, verbose=True)
        agent_chat_history = ChatMessageHistory()
        self.runnable = RunnableWithMessageHistory(
            agent_executor,
            lambda session_id: agent_chat_history,
            input_messages_key="input",
            output_messages_key="output",
            history_messages_key="chat_history",
        )

    def run(self, input_data):
        """Run the LLM agent.
        
        Runs LLM agent with rate limited to once per `wait` seconds.
        """
        logging.info(f"\nRunning {self.role} with input: {input_data}\n")
        dt = time.time() - self._last_run
        if dt < self.wait:
            time.sleep(dt + 1)
        self._last_run = time.time()
        result = self.runnable.invoke(
            {"input": f'{input_data}\n' },
            {"configurable": {"session_id": "unused"}}
        )
        logging.info(f"\n{self.role} output: {result}\n")
        return result