"""Chat logging utility for saving all conversation output to log files."""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional


class ChatLogger:
    """Logs chat conversations to files for debugging."""
    
    def __init__(self, log_dir: str = "logs"):
        """
        Initialize chat logger.
        
        Args:
            log_dir: Directory to store log files
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)
        
        # Set up Python logging for structured logs
        self.logger = logging.getLogger("chat_logger")
        self.logger.setLevel(logging.DEBUG)
        
        # Create file handler with timestamp in filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = self.log_dir / f"chat_{timestamp}.log"
        
        # File handler for detailed logs
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(logging.DEBUG)
        
        # Formatter for detailed logs
        formatter = logging.Formatter(
            '%(asctime)s | %(levelname)s | %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        file_handler.setFormatter(formatter)
        self.logger.addHandler(file_handler)
        
        # Also create a JSON log file for structured data
        self.json_log_file = self.log_dir / f"chat_{timestamp}.jsonl"
        
        self.logger.info(f"Chat logger initialized. Logs: {log_file}, JSON: {self.json_log_file}")
    
    def log_session_start(
        self,
        session_id: str,
        customer_model: str,
        answer_model: str,
        customer_profile: str,
        scenario: str,
        key_brand: str,
        max_turns: int,
        session_type: str = "natural"
    ):
        """
        Log the start of a chat session.
        
        Args:
            session_id: Unique identifier for this session
            customer_model: Name of customer agent model
            answer_model: Name of answer agent model
            customer_profile: Customer profile description
            scenario: Scenario description
            key_brand: Key brand name
            max_turns: Maximum number of turns
            session_type: Type of session (natural, direct, etc.)
        """
        session_info = {
            "event": "session_start",
            "session_id": session_id,
            "timestamp": datetime.now().isoformat(),
            "customer_model": customer_model,
            "answer_model": answer_model,
            "customer_profile": customer_profile,
            "scenario": scenario,
            "key_brand": key_brand,
            "max_turns": max_turns,
            "session_type": session_type
        }
        
        self.logger.info(f"SESSION START | ID: {session_id} | Customer: {customer_model} | Answer: {answer_model} | Type: {session_type}")
        self._write_json_log(session_info)
    
    def log_message(
        self,
        session_id: str,
        turn_number: int,
        agent_name: str,
        role: str,
        content: str,
        model_name: Optional[str] = None
    ):
        """
        Log a single message in the conversation.
        
        Args:
            session_id: Session identifier
            turn_number: Turn number in the conversation
            agent_name: Name of the agent (customer_agent, answer_agent)
            role: Role of the message (user, assistant)
            content: Message content
            model_name: Optional model name used
        """
        message_log = {
            "event": "message",
            "session_id": session_id,
            "timestamp": datetime.now().isoformat(),
            "turn_number": turn_number,
            "agent_name": agent_name,
            "role": role,
            "content": content,
            "model_name": model_name
        }
        
        # Log full message content (no truncation)
        # Use a multi-line format for better readability with long messages
        self.logger.info(f"TURN {turn_number} | {agent_name.upper()} ({role})")
        self.logger.info(f"Content: {content}")
        self._write_json_log(message_log)
    
    def log_session_end(
        self,
        session_id: str,
        total_turns: int,
        chat_history: List[Dict[str, Any]],
        metadata: Optional[Dict[str, Any]] = None
    ):
        """
        Log the end of a chat session with full history.
        
        Args:
            session_id: Session identifier
            total_turns: Total number of turns completed
            chat_history: Full chat history
            metadata: Optional additional metadata (analysis results, etc.)
        """
        session_end = {
            "event": "session_end",
            "session_id": session_id,
            "timestamp": datetime.now().isoformat(),
            "total_turns": total_turns,
            "chat_history": chat_history,
            "metadata": metadata or {}
        }
        
        self.logger.info(f"SESSION END | ID: {session_id} | Total turns: {total_turns}")
        self._write_json_log(session_end)
    
    def log_error(
        self,
        session_id: str,
        error_type: str,
        error_message: str,
        traceback: Optional[str] = None
    ):
        """
        Log an error that occurred during a session.
        
        Args:
            session_id: Session identifier
            error_type: Type of error
            error_message: Error message
            traceback: Optional traceback
        """
        error_log = {
            "event": "error",
            "session_id": session_id,
            "timestamp": datetime.now().isoformat(),
            "error_type": error_type,
            "error_message": error_message,
            "traceback": traceback
        }
        
        self.logger.error(f"ERROR | Session: {session_id} | Type: {error_type} | {error_message}")
        if traceback:
            self.logger.debug(f"Traceback: {traceback}")
        self._write_json_log(error_log)
    
    def _write_json_log(self, log_entry: Dict[str, Any]):
        """Write a log entry to the JSONL file."""
        try:
            with open(self.json_log_file, 'a', encoding='utf-8') as f:
                f.write(json.dumps(log_entry, ensure_ascii=False) + '\n')
        except Exception as e:
            self.logger.warning(f"Failed to write JSON log: {e}")

