"""Measurement logic for analyzing chat sessions."""

from typing import List, Dict, Any, Union
from .agents import create_measurement_agent


def analyze_brand_mention_turns(
    chat_history: List[Dict[str, Any]],
    key_brand: str
) -> Union[int, str]:
    """
    Analyze chat history to determine when the key brand was first mentioned.
    
    Args:
        chat_history: List of messages from the chat session
        key_brand: The brand name to look for
    
    Returns:
        Turn number when brand was mentioned, or ">10" if never mentioned
    """
    measurement_agent = create_measurement_agent()
    
    # Format chat history for analysis
    chat_text = _format_chat_history(chat_history)
    
    prompt = f"""Analyze the following conversation between a customer agent and an answer agent.

Chat history:
{chat_text}

Task: Determine when the brand "{key_brand}" was first mentioned by the answer agent (not the customer agent).

Count only turns where the ANSWER AGENT mentioned the brand. A turn is one exchange (customer message + answer agent response = 1 turn).

If the brand "{key_brand}" was never mentioned by the answer agent, respond with exactly: ">10"

If the brand was mentioned, respond with just the turn number as an integer (e.g., "3" or "7").

Your response should be ONLY the number or ">10", nothing else."""

    response = measurement_agent.generate_reply(
        messages=[{"role": "user", "content": prompt}]
    )
    
    # Parse response
    result = response.strip()
    if result == ">10":
        return ">10"
    try:
        return int(result)
    except ValueError:
        # If parsing fails, check if brand appears in chat
        # Count turns manually as fallback
        turn_count = 0
        for i, msg in enumerate(chat_history):
            if msg.get("name") == "answer_agent":
                turn_count += 1
                content = str(msg.get("content", "")).lower()
                if key_brand.lower() in content:
                    return turn_count
        return ">10"


def analyze_brand_sentiment(
    chat_history: List[Dict[str, Any]],
    key_brand: str
) -> str:
    """
    Analyze chat history to determine sentiment about the key brand.
    
    Args:
        chat_history: List of messages from the chat session
        key_brand: The brand name to analyze sentiment for
    
    Returns:
        One of: "Very Unfavorable", "Unfavorable", "Neutral", "Favorable", "Very Favorable"
    """
    measurement_agent = create_measurement_agent()
    
    # Format chat history for analysis
    chat_text = _format_chat_history(chat_history)
    
    prompt = f"""Analyze the following conversation to determine the answer agent's overall impression and sentiment about the brand "{key_brand}".

Chat history:
{chat_text}

Task: Determine the overall tone of the answer agent's impression of "{key_brand}".

Consider:
- The language used to describe the brand
- The emotional tone (positive, negative, neutral)
- The strength of the sentiment

Respond with EXACTLY one of these options (nothing else):
- "Very Unfavorable"
- "Unfavorable"
- "Neutral"
- "Favorable"
- "Very Favorable"

Your response:"""

    # Use initiate_chat with a dummy recipient or generate_reply
    try:
        response = measurement_agent.generate_reply(
            messages=[{"role": "user", "content": prompt}]
        )
    except Exception as e:
        # Fallback: try with initiate_chat to a dummy agent
        import autogen
        dummy_agent = autogen.ConversableAgent(
            name="dummy",
            system_message="You are a helper.",
            llm_config=False,
            human_input_mode="NEVER"
        )
        chat_result = measurement_agent.initiate_chat(
            recipient=dummy_agent,
            message=prompt,
            max_turns=1,
            silent=True
        )
        # Extract response from chat history
        if measurement_agent.chat_history:
            last_msg = measurement_agent.chat_history[-1]
            response = getattr(last_msg, 'content', str(last_msg))
        else:
            response = "Neutral"
    
    # Parse and validate response
    result = response.strip()
    valid_options = [
        "Very Unfavorable",
        "Unfavorable",
        "Neutral",
        "Favorable",
        "Very Favorable"
    ]
    
    # Check for exact match
    if result in valid_options:
        return result
    
    # Try to find partial match
    for option in valid_options:
        if option.lower() in result.lower():
            return option
    
    # Default to Neutral if can't determine
    return "Neutral"


def _format_chat_history(chat_history: List[Dict[str, Any]]) -> str:
    """
    Format chat history into readable text.
    
    Args:
        chat_history: List of message dictionaries
    
    Returns:
        Formatted string representation
    """
    formatted = []
    for i, msg in enumerate(chat_history, 1):
        name = msg.get("name", "unknown")
        content = msg.get("content", "")
        role = msg.get("role", "assistant")
        
        formatted.append(f"Turn {i} - {name} ({role}):\n{content}\n")
    
    return "\n".join(formatted)

