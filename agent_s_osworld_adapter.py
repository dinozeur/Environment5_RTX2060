"""
Agent S OSWorld Adapter

Bridges the local Agent S stack (worker + grounding server) with the OSWorld
benchmark harness.
"""

from __future__ import annotations

import logging
import os
import sys
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "gui_agents"))

from gui_agents.s3.agents.agent_s import AgentS3
from gui_agents.s3.agents.grounding import OSWorldACI

logger = logging.getLogger("agent_s_osworld_adapter")


def _remove_generate_suffix(url: str) -> str:
    """Trim trailing /generate from a grounding URL so we can form /v1 endpoints."""
    if url.endswith("/generate"):
        return url[: -len("/generate")]
    return url


class AgentSOSWorldAdapter:
    """OSWorld-compatible agent backed by the local Agent S deployment."""

    def __init__(
        self,
        model: str = "gpt-4o",  # Unused but kept for compatibility with OSWorld CLI
        max_tokens: int = 2048,  # Increased for more detailed reasoning
        top_p: float = 0.95,  # Slightly increased for more diverse outputs
        temperature: float = 0.3,  # Slightly increased for better exploration
        action_space: str = "pyautogui",
        observation_type: str = "screenshot",
        max_trajectory_length: int = 8,  # Increased to maintain more context
        grounding_url: str = "http://localhost:8080/generate",
        main_model_url: str = "http://localhost:11434/v1",
        main_model_name: str = "qwen2.5-coder:3b",
        screen_width: int = 1920,
        screen_height: int = 1080,
        platform: str = "linux",
        **kwargs: Any,
    ) -> None:
        self.platform = platform
        self.max_tokens = max_tokens
        self.top_p = top_p
        self.temperature = temperature
        self.action_space = action_space
        self.observation_type = observation_type
        self.max_trajectory_length = max_trajectory_length
        self.main_model_url = main_model_url.rstrip("/")
        self.main_model_name = main_model_name
        self.vm_ip: str | None = None
        self.screen_width = screen_width
        self.screen_height = screen_height

        grounding_root = _remove_generate_suffix(grounding_url.rstrip("/"))
        if grounding_root.endswith("/v1"):
            self.grounding_base = grounding_root
        else:
            self.grounding_base = f"{grounding_root}/v1"

        self.worker_engine_params = {
            "engine_type": "openai",
            "model": self.main_model_name,
            "base_url": self.main_model_url,
            "api_key": "ollama",
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "top_p": self.top_p,
        }

        self.engine_params_for_generation = {
            "engine_type": "openai",
            "model": self.main_model_name,
            "base_url": self.main_model_url,
            "api_key": "ollama",
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

        self.engine_params_for_grounding = {
            "engine_type": "openai",
            "model": "Qwen/Qwen2-VL-2B-Instruct",
            "base_url": self.grounding_base,
            "api_key": "local",
            "grounding_width": self.screen_width,
            "grounding_height": self.screen_height,
        }

        mock_env = SimpleNamespace(controller=None)
        self.grounding_agent = OSWorldACI(
            env=mock_env,
            platform=self.platform,
            engine_params_for_generation=self.engine_params_for_generation,
            engine_params_for_grounding=self.engine_params_for_grounding,
            width=self.screen_width,
            height=self.screen_height,
        )

        try:
            self.agent = AgentS3(
                worker_engine_params=self.worker_engine_params,
                grounding_agent=self.grounding_agent,
                platform=self.platform,
                max_trajectory_length=self.max_trajectory_length,
                enable_reflection=False,
            )
            logger.info("Agent S3 initialized successfully with local models")
        except Exception as exc:
            logger.error("Failed to initialize Agent S3: %s", exc)
            self.agent = None

        logger.info("Agent configuration:")
        logger.info("  - Main model: %s @ %s", self.main_model_name, self.main_model_url)
        logger.info("  - Grounding server: %s", grounding_url)
        logger.info("  - Action space: %s", self.action_space)

    def reset(self, runtime_logger: logging.Logger | None = None, vm_ip: str | None = None, **_) -> None:
        """Reset agent state before each OSWorld task."""
        self.vm_ip = vm_ip or self.vm_ip
        if self.agent:
            self.agent.reset()
        # Clear grounding buffers
        self.grounding_agent.notes.clear()
        self.grounding_agent.obs = None
        self.grounding_agent.current_task_instruction = None
        self.grounding_agent.last_code_agent_result = None
        logger.info("Agent reset for new task (vm_ip=%s)", self.vm_ip)

    def predict(self, instruction: str, observation: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
        """Generate the next action(s) using Agent S."""
        if not self.agent:
            logger.warning("Agent S3 not initialized. Falling back to center click.")
            action = "pyautogui.click(960, 540)"
            return {"fallback": True}, [action]

        if "screenshot" not in observation:
            logger.warning("Observation missing screenshot; passing empty bytes to Agent S")

        agent_obs = {
            "screenshot": observation.get("screenshot", b""),
        }
        if observation.get("a11y_tree"):
            agent_obs["a11y_tree"] = observation["a11y_tree"]

        try:
            info, actions = self.agent.predict(instruction, agent_obs)
            thought = info.get("plan", "Processing task")
            response_text = f"Thought: {thought}\n\nActions: {len(actions)}"
            logger.info("Generated %d action(s)", len(actions))
            return {"response": response_text, **info}, actions
        except Exception as exc:
            logger.error("Agent S prediction failed: %s", exc)
            fallback = "pyautogui.click(960, 540)"
            return {"error": str(exc)}, [fallback]


# Maintain backwards compatibility with run_osworld_eval imports
class PromptAgent(AgentSOSWorldAdapter):
    pass


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    adapter = AgentSOSWorldAdapter(
        grounding_url="http://localhost:8080/generate",
        main_model_url="http://localhost:11434/v1",
        main_model_name="qwen2.5-coder:3b",
    )
    dummy_obs = {"screenshot": b"\x00" * 10}
    resp, acts = adapter.predict("Open a terminal", dummy_obs)
    print("Response:", resp)
    print("Actions:", acts)
