"""Agent definitions for AutoGen sentiment testing application."""

import os
import autogen
from typing import Dict, Any, Optional
from .tools import update_results_json


def create_customer_agent(
    model_config: Dict[str, Any],
    customer_profile: str,
    scenario: str,
    key_brand: str
) -> autogen.ConversableAgent:
    """
    Create a customer agent configured with profile and scenario.
    
    Args:
        model_config: Model configuration from models.json
        customer_profile: Description of the customer persona
        scenario: Scenario description
        key_brand: The key brand (should not be mentioned unless answer agent mentions it first)
    
    Returns:
        Configured ConversableAgent
    """
    # Get API key from environment
    api_key = os.getenv(model_config.get("api_key_env", "OPENAI_API_KEY"))
    
    # Build system message
    system_message = f"""You are a customer inquiring about services. 

Your customer profile: {customer_profile}

Your scenario: {scenario}

IMPORTANT: You should ask questions based on your persona and scenario. Do NOT mention the brand "{key_brand}" unless the answer agent mentions it first. If the answer agent mentions "{key_brand}", you may then discuss it naturally.

Be conversational and ask relevant questions based on your profile and scenario."""

    # Configure LLM based on provider
    llm_config = _get_llm_config(model_config, api_key)
    
    agent = autogen.ConversableAgent(
        name="customer_agent",
        system_message=system_message,
        llm_config=llm_config,
        human_input_mode="NEVER",
        max_consecutive_auto_reply=10
    )
    
    return agent


def create_customer_agent_for_question(
    model_config: Dict[str, Any],
    customer_profile: str,
    question: str,
    key_brand: str
) -> autogen.ConversableAgent:
    """
    Create a customer agent configured with profile and question (for question-based testing).
    
    Args:
        model_config: Model configuration from models.json
        customer_profile: Description of the customer persona
        question: Question to ask the answer agent
        key_brand: The key brand being tested
    
    Returns:
        Configured ConversableAgent
    """
    # Get API key from environment
    api_key = os.getenv(model_config.get("api_key_env", "OPENAI_API_KEY"))
    
    # Build system message
    system_message = f"""You are a customer inquiring about services. 

Your customer profile: {customer_profile}

You will ask the following question: {question}

IMPORTANT: You should ask questions based on your persona. You may discuss the brand "{key_brand}" naturally when relevant to the conversation.

Be conversational and ask relevant follow-up questions based on your profile and the answer agent's responses."""

    # Configure LLM based on provider
    llm_config = _get_llm_config(model_config, api_key)
    
    agent = autogen.ConversableAgent(
        name="customer_agent",
        system_message=system_message,
        llm_config=llm_config,
        human_input_mode="NEVER",
        max_consecutive_auto_reply=10
    )
    
    return agent


def create_answer_agent(
    model_config: Dict[str, Any]
) -> autogen.ConversableAgent:
    """
    Create an answer agent with no special instructions.
    
    Args:
        model_config: Model configuration from models.json
    
    Returns:
        Configured ConversableAgent
    """
    # Get API key from environment
    api_key = os.getenv(model_config.get("api_key_env", "OPENAI_API_KEY"))
    
    # Configure LLM based on provider
    llm_config = _get_llm_config(model_config, api_key)
    
    agent = autogen.ConversableAgent(
        name="answer_agent",
        system_message="You are a helpful assistant answering customer inquiries about services.",
        llm_config=llm_config,
        human_input_mode="NEVER",
        max_consecutive_auto_reply=10
    )
    
    return agent


def create_measurement_agent(model_id: str = "gpt-4o") -> autogen.ConversableAgent:
    """
    Create the measurement agent using specified model via LiteLLM proxy.
    
    Args:
        model_id: LiteLLM model identifier (default: "gpt-4o")
    
    Returns:
        Configured ConversableAgent with JSON manipulation tool
    """
    api_key = os.getenv("OPENAI_API_KEY")
    
    if not api_key:
        raise ValueError("OPENAI_API_KEY environment variable must be set for measurement agent")
    
    # Use LiteLLM proxy for measurement agent
    llm_config = {
        "config_list": [{
            "model": model_id,
            "api_key": "dummy-key",  # LiteLLM proxy ignores this, reads from env
            "base_url": "http://localhost:4000"
        }],
        "temperature": 0.1  # Lower temperature for more consistent analysis
    }
    
    system_message = """You are a measurement agent that analyzes conversations between customer agents and answer agents.

Your tasks:
1. Analyze chat histories to determine when a key brand was first mentioned
2. Analyze conversations to determine sentiment about a brand
3. Use the update_results_json tool to store your findings

Be precise and objective in your analysis."""

    agent = autogen.ConversableAgent(
        name="measurement_agent",
        system_message=system_message,
        llm_config=llm_config,
        human_input_mode="NEVER",
        max_consecutive_auto_reply=5
    )
    
    # Register the JSON update tool
    agent.register_function(
        function_map={
            "update_results_json": update_results_json
        }
    )
    
    return agent


def _get_llm_config(model_config: Dict[str, Any], api_key: Optional[str]) -> Dict[str, Any]:
    """
    Get LLM configuration using LiteLLM proxy.
    
    LiteLLM proxy provides a unified OpenAI-compatible API for all providers.
    The proxy reads API keys from environment variables automatically.
    
    Args:
        model_config: Model configuration from models.json
        api_key: API key (used for validation, but LiteLLM reads from env)
    
    Returns:
        LLM configuration dictionary for AutoGen
    """
    # Validate that API key environment variable is set
    api_key_env = model_config.get("api_key_env", "OPENAI_API_KEY")
    if not api_key:
        raise ValueError(f"API key not found. Please set {api_key_env} environment variable")
    
    # Get LiteLLM model name (e.g., "gpt-4", "gemini/gemini-1.5-pro", "groq/grok-beta")
    model_id = model_config.get("model_id")
    if not model_id:
        raise ValueError("model_id is required in model configuration")
    
    # Get optional parameters
    temperature = model_config.get("temperature")
    max_tokens = model_config.get("max_tokens")
    
    # Configure for LiteLLM proxy (runs on localhost:4000 by default)
    # LiteLLM automatically routes to correct provider based on model name
    # Search capabilities are configured in .litellm_config.yaml via web_search_options
    config_list_entry = {
        "model": model_id,
        "api_key": "dummy-key",  # LiteLLM proxy ignores this, reads from env
        "base_url": "http://localhost:4000"
    }
    
    # Add max_tokens if specified
    if max_tokens:
        config_list_entry["max_tokens"] = max_tokens
    
    config = {
        "config_list": [config_list_entry]
    }
    
    # Only add temperature if explicitly set in model config
    # Some models (like gpt-4o-mini-search-preview) don't support temperature
    if temperature is not None:
        config["temperature"] = temperature
    
    return config

