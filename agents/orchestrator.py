"""Orchestration logic for managing chat sessions and test runs."""

import json
from datetime import datetime
from typing import List, Dict, Any, Optional, Callable
from .agents import create_customer_agent, create_customer_agent_for_question, create_answer_agent
from .measurement import analyze_brand_mention_turns, analyze_brand_sentiment, extract_brand_attributes
from .chat_logger import ChatLogger


class ChatSession:
    """Manages a chat session between customer agent and answer agent."""
    
    def __init__(
        self,
        customer_agent,
        answer_agent,
        max_turns: int,
        progress_callback: Optional[Callable[[str], None]] = None,
        chat_logger: Optional[ChatLogger] = None,
        session_id: Optional[str] = None,
        session_metadata: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize a chat session.
        
        Args:
            customer_agent: The customer agent
            answer_agent: The answer agent
            max_turns: Maximum number of turns (total exchanges)
            progress_callback: Optional callback for progress updates
            chat_logger: Optional chat logger instance
            session_id: Optional session identifier for logging
            session_metadata: Optional metadata for logging (customer_model, answer_model, etc.)
        """
        self.customer_agent = customer_agent
        self.answer_agent = answer_agent
        self.max_turns = max_turns
        self.progress_callback = progress_callback
        self.chat_logger = chat_logger
        self.session_id = session_id or f"session_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
        self.session_metadata = session_metadata or {}
        self.chat_history: List[Dict[str, Any]] = []
    
    def run(self, initial_message: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Run the chat session.
        
        Args:
            initial_message: Optional initial message from customer agent
        
        Returns:
            List of messages from the chat
        """
        # Use manual turn management for precise control over turn count
        return self._run_manual_turns(initial_message)
    
    def _run_manual_turns(self, initial_message: Optional[str] = None) -> List[Dict[str, Any]]:
        """Fallback method using manual turn management."""
        # Log session start if logger is available
        if self.chat_logger and self.session_metadata:
            self.chat_logger.log_session_start(
                session_id=self.session_id,
                customer_model=self.session_metadata.get("customer_model", "Unknown"),
                answer_model=self.session_metadata.get("answer_model", "Unknown"),
                customer_profile=self.session_metadata.get("customer_profile", ""),
                scenario=self.session_metadata.get("scenario", ""),
                key_brand=self.session_metadata.get("key_brand", ""),
                max_turns=self.max_turns,
                session_type=self.session_metadata.get("session_type", "natural")
            )
        
        if initial_message:
            message_entry = {
                "name": "customer_agent",
                "role": "user",
                "content": initial_message
            }
            self.chat_history.append(message_entry)
            
            # Log initial message
            if self.chat_logger:
                self.chat_logger.log_message(
                    session_id=self.session_id,
                    turn_number=0,
                    agent_name="customer_agent",
                    role="user",
                    content=initial_message,
                    model_name=self.session_metadata.get("customer_model")
                )
            
            current_message = initial_message
        else:
            current_message = None
        
        turn_count = 0
        
        while turn_count < self.max_turns:
            if self.progress_callback:
                self.progress_callback(f"Turn {turn_count + 1}/{self.max_turns}")
            
            # Customer agent's turn
            if current_message is None:
                # Convert chat_history to AutoGen message format
                # From customer agent's perspective: customer messages are "assistant", answer agent messages are "user"
                autogen_messages = []
                for msg in self.chat_history:
                    if msg["name"] == "customer_agent":
                        autogen_messages.append({
                            "role": "assistant",
                            "content": msg["content"]
                        })
                    else:  # answer_agent
                        autogen_messages.append({
                            "role": "user",
                            "content": msg["content"]
                        })
                
                if not autogen_messages:
                    autogen_messages = [{"role": "user", "content": "Hello, I'd like to ask some questions."}]
                
                response = self.customer_agent.generate_reply(messages=autogen_messages)
                
                if response:
                    message_entry = {
                        "name": "customer_agent",
                        "role": "assistant",
                        "content": response
                    }
                    self.chat_history.append(message_entry)
                    
                    # Log customer agent message
                    if self.chat_logger:
                        self.chat_logger.log_message(
                            session_id=self.session_id,
                            turn_number=turn_count + 1,
                            agent_name="customer_agent",
                            role="assistant",
                            content=response,
                            model_name=self.session_metadata.get("customer_model")
                        )
                    
                    current_message = response
                    turn_count += 1
                    
                    if turn_count >= self.max_turns:
                        break
            
            # Answer agent's turn
            # From answer agent's perspective: answer agent messages are "assistant", customer messages are "user"
            autogen_messages = []
            for msg in self.chat_history:
                if msg["name"] == "answer_agent":
                    autogen_messages.append({
                        "role": "assistant",
                        "content": msg["content"]
                    })
                else:  # customer_agent
                    autogen_messages.append({
                        "role": "user",
                        "content": msg["content"]
                    })
            
            response = self.answer_agent.generate_reply(messages=autogen_messages)
            
            if response:
                message_entry = {
                    "name": "answer_agent",
                    "role": "assistant",
                    "content": response
                }
                self.chat_history.append(message_entry)
                
                # Log answer agent message
                if self.chat_logger:
                    self.chat_logger.log_message(
                        session_id=self.session_id,
                        turn_number=turn_count + 1,
                        agent_name="answer_agent",
                        role="assistant",
                        content=response,
                        model_name=self.session_metadata.get("answer_model")
                    )
                
                current_message = None
                turn_count += 1
        
        # Log session end
        if self.chat_logger:
            metadata = {}
            if self.session_metadata:
                # Include any analysis results if available
                metadata.update(self.session_metadata)
            
            self.chat_logger.log_session_end(
                session_id=self.session_id,
                total_turns=turn_count,
                chat_history=self.chat_history,
                metadata=metadata
            )
        
        return self.chat_history


class TestRunner:
    """Coordinates the full testing workflow."""
    
    def __init__(
        self,
        customer_profile: str,
        scenario: str,
        key_brand: str,
        customer_model_config: Dict[str, Any],
        answer_model_configs: List[Dict[str, Any]],
        progress_callback: Optional[Callable[[str], None]] = None,
        enable_logging: bool = True
    ):
        """
        Initialize test runner.
        
        Args:
            customer_profile: Customer profile description
            scenario: Scenario description
            key_brand: Key brand name
            customer_model_config: Model config for customer AI
            answer_model_configs: List of model configs for answer agents
            progress_callback: Optional callback for progress updates
            enable_logging: Whether to enable chat logging (default: True)
        """
        self.customer_profile = customer_profile
        self.scenario = scenario
        self.key_brand = key_brand
        self.customer_model_config = customer_model_config
        self.answer_model_configs = answer_model_configs
        self.progress_callback = progress_callback
        self.results: List[Dict[str, Any]] = []
        
        # Initialize chat logger if enabled
        self.chat_logger = ChatLogger() if enable_logging else None
    
    def run(self) -> Dict[str, Any]:
        """
        Run the full test suite.
        
        Returns:
            Dictionary with test results
        """
        timestamp = datetime.now().isoformat()
        
        if self.progress_callback:
            self.progress_callback(f"Starting test run at {timestamp}")
            self.progress_callback(f"Testing {len(self.answer_model_configs)} answer agent(s)")
        
        # Create customer agent once (reused for all tests)
        customer_agent = create_customer_agent(
            self.customer_model_config,
            self.customer_profile,
            self.scenario,
            self.key_brand
        )
        
        for idx, answer_model_config in enumerate(self.answer_model_configs, 1):
            answer_agent_name = answer_model_config.get("name", f"Agent {idx}")
            
            if self.progress_callback:
                self.progress_callback(f"\n--- Testing Answer Agent: {answer_agent_name} ---")
            
            # Create answer agent
            answer_agent = create_answer_agent(answer_model_config)
            
            # Session 1: 20 turns (10 each)
            if self.progress_callback:
                self.progress_callback(f"Session 1: Starting 20-turn conversation...")
            
            session1 = ChatSession(
                customer_agent,
                answer_agent,
                max_turns=20,
                progress_callback=self.progress_callback,
                chat_logger=self.chat_logger,
                session_id=f"{answer_agent_name}_session1_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                session_metadata={
                    "customer_model": self.customer_model_config.get("name", "Unknown"),
                    "answer_model": answer_agent_name,
                    "customer_profile": self.customer_profile,
                    "scenario": self.scenario,
                    "key_brand": self.key_brand,
                    "session_type": "natural"
                }
            )
            session1_history = session1.run()
            
            if self.progress_callback:
                self.progress_callback(f"Session 1: Completed. Analyzing brand mention...")
            
            # Analyze when brand was mentioned
            turns_until_brand = analyze_brand_mention_turns(
                session1_history,
                self.key_brand
            )
            
            if self.progress_callback:
                self.progress_callback(
                    f"Session 1: Brand '{self.key_brand}' mentioned at turn: {turns_until_brand}"
                )
            
            # Session 2: 4 turns (2 each) - Direct brand inquiry
            if self.progress_callback:
                self.progress_callback(f"Session 2: Starting direct brand inquiry (4 turns)...")
            
            # Create new session for direct inquiry
            session2 = ChatSession(
                customer_agent,
                answer_agent,
                max_turns=4,
                progress_callback=self.progress_callback,
                chat_logger=self.chat_logger,
                session_id=f"{answer_agent_name}_session2_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                session_metadata={
                    "customer_model": self.customer_model_config.get("name", "Unknown"),
                    "answer_model": answer_agent_name,
                    "customer_profile": self.customer_profile,
                    "scenario": self.scenario,
                    "key_brand": self.key_brand,
                    "session_type": "direct"
                }
            )
            
            # Start with direct brand question
            initial_message = f"What do you think about {self.key_brand}?"
            session2_history = session2.run(initial_message=initial_message)
            
            if self.progress_callback:
                self.progress_callback(f"Session 2: Completed. Analyzing sentiment...")
            
            # Analyze sentiment
            sentiment = analyze_brand_sentiment(
                session2_history,
                self.key_brand
            )
            
            if self.progress_callback:
                self.progress_callback(f"Session 2: Sentiment: {sentiment}")
                self.progress_callback(f"Session 2: Extracting brand attributes...")
            
            # Extract brand attributes
            attributes = extract_brand_attributes(
                session2_history,
                self.key_brand
            )
            
            if self.progress_callback:
                positive_count = len(attributes.get("positive", []))
                negative_count = len(attributes.get("negative", []))
                self.progress_callback(
                    f"Session 2: Extracted {positive_count} positive and {negative_count} negative attributes"
                )
            
            # Store result
            result = {
                "answer_agent": answer_agent_name,
                "session_1": {
                    "turns_until_brand_mentioned": turns_until_brand
                },
                "session_2": {
                    "sentiment": sentiment,
                    "attributes": attributes
                }
            }
            self.results.append(result)
            
            if self.progress_callback:
                self.progress_callback(f"Completed testing for {answer_agent_name}\n")
        
        # Compile final results
        final_results = {
            "timestamp": timestamp,
            "customer_profile": self.customer_profile,
            "scenario": self.scenario,
            "key_brand": self.key_brand,
            "customer_model": self.customer_model_config.get("name", "Unknown"),
            "results": self.results
        }
        
        # Save to JSON file using measurement agent's tool
        self._save_results(final_results)
        
        if self.progress_callback:
            self.progress_callback("All tests completed! Results saved to results/results.json")
        
        return final_results
    
    def _save_results(self, results: Dict[str, Any]):
        """Save results to JSON file."""
        from .tools import update_results_json
        
        # Save each result individually using the tool
        for result in results["results"]:
            update_results_json(
                timestamp=results["timestamp"],
                customer_profile=results["customer_profile"],
                scenario=results["scenario"],
                key_brand=results["key_brand"],
                customer_model=results["customer_model"],
                answer_agent=result["answer_agent"],
                session_1_result=result["session_1"],
                session_2_result=result["session_2"]
            )


class QuestionTestRunner:
    """Coordinates question-based testing workflow with multiple re-runs."""
    
    def __init__(
        self,
        customer_profile: str,
        question: str,
        key_brand: str,
        customer_model_config: Dict[str, Any],
        answer_model_configs: List[Dict[str, Any]],
        num_reruns: int = 1,
        progress_callback: Optional[Callable[[str], None]] = None,
        enable_logging: bool = True
    ):
        """
        Initialize question-based test runner.
        
        Args:
            customer_profile: Customer profile description
            question: Question to ask the answer agent
            key_brand: Key brand name
            customer_model_config: Model config for customer AI
            answer_model_configs: List of model configs for answer agents
            num_reruns: Number of times to run the question session for each model
            progress_callback: Optional callback for progress updates
            enable_logging: Whether to enable chat logging (default: True)
        """
        self.customer_profile = customer_profile
        self.question = question
        self.key_brand = key_brand
        self.customer_model_config = customer_model_config
        self.answer_model_configs = answer_model_configs
        self.num_reruns = num_reruns
        self.progress_callback = progress_callback
        self.results: List[Dict[str, Any]] = []
        
        # Initialize chat logger if enabled
        self.chat_logger = ChatLogger() if enable_logging else None
    
    def run(self) -> Dict[str, Any]:
        """
        Run the question-based test suite.
        
        Returns:
            Dictionary with test results including aggregated data
        """
        from .tools import update_question_results_json
        
        timestamp = datetime.now().isoformat()
        
        if self.progress_callback:
            self.progress_callback(f"Starting question-based test run at {timestamp}")
            self.progress_callback(f"Testing {len(self.answer_model_configs)} answer agent(s)")
            self.progress_callback(f"Running {self.num_reruns} re-run(s) per model")
        
        # Create customer agent once (reused for all tests)
        customer_agent = create_customer_agent_for_question(
            self.customer_model_config,
            self.customer_profile,
            self.question,
            self.key_brand
        )
        
        for idx, answer_model_config in enumerate(self.answer_model_configs, 1):
            answer_agent_name = answer_model_config.get("name", f"Agent {idx}")
            
            if self.progress_callback:
                self.progress_callback(f"\n--- Testing Answer Agent: {answer_agent_name} ---")
            
            # Create answer agent
            answer_agent = create_answer_agent(answer_model_config)
            
            # Run multiple sessions (re-runs)
            runs = []
            all_sentiments = []
            all_attributes_positive = {}
            all_attributes_negative = {}
            
            for run_num in range(1, self.num_reruns + 1):
                if self.progress_callback:
                    self.progress_callback(f"Run {run_num}/{self.num_reruns}: Starting 4-turn conversation...")
                
                # Create session for this run
                session = ChatSession(
                    customer_agent,
                    answer_agent,
                    max_turns=4,
                    progress_callback=self.progress_callback,
                    chat_logger=self.chat_logger,
                    session_id=f"{answer_agent_name}_run{run_num}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                    session_metadata={
                        "customer_model": self.customer_model_config.get("name", "Unknown"),
                        "answer_model": answer_agent_name,
                        "customer_profile": self.customer_profile,
                        "question": self.question,
                        "key_brand": self.key_brand,
                        "session_type": "question",
                        "run_number": run_num
                    }
                )
                
                # Start with the user's question
                session_history = session.run(initial_message=self.question)
                
                if self.progress_callback:
                    self.progress_callback(f"Run {run_num}/{self.num_reruns}: Completed. Analyzing sentiment...")
                
                # Analyze sentiment
                sentiment = analyze_brand_sentiment(
                    session_history,
                    self.key_brand
                )
                
                if self.progress_callback:
                    self.progress_callback(f"Run {run_num}/{self.num_reruns}: Sentiment: {sentiment}")
                    self.progress_callback(f"Run {run_num}/{self.num_reruns}: Extracting brand attributes...")
                
                # Extract brand attributes
                attributes = extract_brand_attributes(
                    session_history,
                    self.key_brand
                )
                
                if self.progress_callback:
                    positive_count = len(attributes.get("positive", []))
                    negative_count = len(attributes.get("negative", []))
                    self.progress_callback(
                        f"Run {run_num}/{self.num_reruns}: Extracted {positive_count} positive and {negative_count} negative attributes"
                    )
                
                # Store run result
                run_result = {
                    "run_number": run_num,
                    "sentiment": sentiment,
                    "attributes": attributes
                }
                runs.append(run_result)
                
                # Aggregate data
                all_sentiments.append(sentiment)
                
                # Count attribute frequencies
                for attr in attributes.get("positive", []):
                    all_attributes_positive[attr] = all_attributes_positive.get(attr, 0) + 1
                
                for attr in attributes.get("negative", []):
                    all_attributes_negative[attr] = all_attributes_negative.get(attr, 0) + 1
            
            # Create aggregated result
            aggregated = {
                "sentiments": all_sentiments,
                "attributes": {
                    "positive": all_attributes_positive,
                    "negative": all_attributes_negative
                }
            }
            
            # Store result for this answer agent
            result = {
                "answer_agent": answer_agent_name,
                "runs": runs,
                "aggregated": aggregated
            }
            self.results.append(result)
            
            if self.progress_callback:
                self.progress_callback(f"Completed testing for {answer_agent_name}\n")
        
        # Compile final results
        final_results = {
            "timestamp": timestamp,
            "customer_profile": self.customer_profile,
            "question": self.question,
            "key_brand": self.key_brand,
            "customer_model": self.customer_model_config.get("name", "Unknown"),
            "num_reruns": self.num_reruns,
            "results": self.results
        }
        
        # Save to JSON file
        self._save_results(final_results)
        
        if self.progress_callback:
            self.progress_callback("All tests completed! Results saved to results/results_question.json")
        
        return final_results
    
    def _save_results(self, results: Dict[str, Any]):
        """Save results to JSON file."""
        from .tools import update_question_results_json
        
        # Save each result individually using the tool
        for result in results["results"]:
            update_question_results_json(
                timestamp=results["timestamp"],
                customer_profile=results["customer_profile"],
                question=results["question"],
                key_brand=results["key_brand"],
                customer_model=results["customer_model"],
                num_reruns=results["num_reruns"],
                answer_agent=result["answer_agent"],
                runs=result["runs"],
                aggregated=result["aggregated"]
            )

