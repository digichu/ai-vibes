"""Tools for the MeasurementAgent to manipulate JSON results file."""

import json
import os
from pathlib import Path
from typing import Dict, Any, List


def update_results_json(
    timestamp: str,
    customer_profile: str,
    scenario: str,
    key_brand: str,
    customer_model: str,
    answer_agent: str,
    session_1_result: Dict[str, Any],
    session_2_result: Dict[str, Any]
) -> str:
    """
    Update the results.json file with new measurement data.
    
    Args:
        timestamp: ISO format timestamp
        customer_profile: Customer profile description
        scenario: Scenario description
        key_brand: The key brand being tested
        customer_model: Model used for customer AI
        answer_agent: Model name of the answer agent
        session_1_result: Result from session 1 (turns_until_brand_mentioned)
        session_2_result: Result from session 2, containing:
            - sentiment: Sentiment analysis result (e.g., "Favorable", "Unfavorable")
            - attributes: Dictionary with categorized brand attributes:
                {"positive": ["word1", "word2"], "negative": ["word3"]}
    
    Returns:
        Success message
    """
    results_dir = Path(__file__).parent.parent / "results"
    results_dir.mkdir(exist_ok=True)
    results_file = results_dir / "results.json"
    
    # Load existing results or create new structure
    if results_file.exists():
        try:
            with open(results_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except (json.JSONDecodeError, IOError):
            data = {
                "timestamp": timestamp,
                "customer_profile": customer_profile,
                "scenario": scenario,
                "key_brand": key_brand,
                "customer_model": customer_model,
                "results": []
            }
    else:
        data = {
            "timestamp": timestamp,
            "customer_profile": customer_profile,
            "scenario": scenario,
            "key_brand": key_brand,
            "customer_model": customer_model,
            "results": []
        }
    
    # Update metadata if this is a new test run
    if data.get("timestamp") != timestamp:
        data["timestamp"] = timestamp
        data["customer_profile"] = customer_profile
        data["scenario"] = scenario
        data["key_brand"] = key_brand
        data["customer_model"] = customer_model
        data["results"] = []
    
    # Check if result for this answer agent already exists
    existing_result = None
    for result in data["results"]:
        if result.get("answer_agent") == answer_agent:
            existing_result = result
            break
    
    # Create or update result entry
    result_entry = {
        "answer_agent": answer_agent,
        "session_1": session_1_result,
        "session_2": session_2_result
    }
    
    if existing_result:
        # Update existing result
        existing_result.update(result_entry)
    else:
        # Add new result
        data["results"].append(result_entry)
    
    # Write back to file
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    
    return f"Successfully updated results.json with data for {answer_agent}"


def update_question_results_json(
    timestamp: str,
    customer_profile: str,
    question: str,
    key_brand: str,
    customer_model: str,
    num_reruns: int,
    answer_agent: str,
    runs: List[Dict[str, Any]],
    aggregated: Dict[str, Any]
) -> str:
    """
    Update the results_question.json file with new question-based test data.
    
    Args:
        timestamp: ISO format timestamp
        customer_profile: Customer profile description
        question: Question that was asked
        key_brand: The key brand being tested
        customer_model: Model used for customer AI
        num_reruns: Number of re-runs performed
        answer_agent: Model name of the answer agent
        runs: List of individual run results, each containing:
            - run_number: Run number (1, 2, 3, ...)
            - sentiment: Sentiment analysis result
            - attributes: Dictionary with categorized brand attributes
        aggregated: Aggregated results containing:
            - sentiments: List of all sentiment values
            - attributes: Dictionary with frequency counts:
                {"positive": {"word1": 3, "word2": 2}, "negative": {"word3": 1}}
    
    Returns:
        Success message
    """
    results_dir = Path(__file__).parent.parent / "results"
    results_dir.mkdir(exist_ok=True)
    results_file = results_dir / "results_question.json"
    
    # Load existing results or create new structure
    if results_file.exists():
        try:
            with open(results_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except (json.JSONDecodeError, IOError):
            data = {
                "timestamp": timestamp,
                "customer_profile": customer_profile,
                "question": question,
                "key_brand": key_brand,
                "customer_model": customer_model,
                "num_reruns": num_reruns,
                "results": []
            }
    else:
        data = {
            "timestamp": timestamp,
            "customer_profile": customer_profile,
            "question": question,
            "key_brand": key_brand,
            "customer_model": customer_model,
            "num_reruns": num_reruns,
            "results": []
        }
    
    # Update metadata if this is a new test run
    if data.get("timestamp") != timestamp:
        data["timestamp"] = timestamp
        data["customer_profile"] = customer_profile
        data["question"] = question
        data["key_brand"] = key_brand
        data["customer_model"] = customer_model
        data["num_reruns"] = num_reruns
        data["results"] = []
    
    # Check if result for this answer agent already exists
    existing_result = None
    for result in data["results"]:
        if result.get("answer_agent") == answer_agent:
            existing_result = result
            break
    
    # Create or update result entry
    result_entry = {
        "answer_agent": answer_agent,
        "runs": runs,
        "aggregated": aggregated
    }
    
    if existing_result:
        # Update existing result
        existing_result.update(result_entry)
    else:
        # Add new result
        data["results"].append(result_entry)
    
    # Write back to file
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    
    return f"Successfully updated results_question.json with data for {answer_agent}"

