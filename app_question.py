"""Main GUI application for question-based AutoGen sentiment testing."""

import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox
import json
import threading
import subprocess
import time
import os
import sys
import traceback
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from urllib.request import urlopen, Request
from urllib.error import URLError, HTTPError
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

from agents.orchestrator import QuestionTestRunner


class ProxyLoadingScreen:
    """Loading screen that checks and starts LiteLLM proxy before proceeding."""
    
    def __init__(self, root):
        self.root = root
        self.root.title("Starting AI Question-Based Testing Application")
        self.root.geometry("600x500")
        self.root.resizable(False, False)
        
        # Center the window
        self.root.update_idletasks()
        x = (self.root.winfo_screenwidth() // 2) - (600 // 2)
        y = (self.root.winfo_screenheight() // 2) - (500 // 2)
        self.root.geometry(f"600x500+{x}+{y}")
        
        # State
        self.proxy_process = None
        self.proxy_port = os.getenv("LITELLM_PROXY_PORT", "4000")
        self.proxy_host = "localhost"
        self.status_var = tk.StringVar(value="Initializing...")
        self.error_details = ""
        
        # Create UI
        self._create_ui()
        
        # Start proxy check in background thread
        self._start_proxy_check()
    
    def _create_ui(self):
        """Create the loading screen UI."""
        main_frame = ttk.Frame(self.root, padding="20")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Title
        title_label = ttk.Label(
            main_frame,
            text="AI Question-Based Testing Application",
            font=("Arial", 16, "bold")
        )
        title_label.pack(pady=(0, 20))
        
        # Status label
        status_label = ttk.Label(
            main_frame,
            textvariable=self.status_var,
            font=("Arial", 11)
        )
        status_label.pack(pady=(0, 20))
        
        # Progress bar (indeterminate mode)
        self.progress = ttk.Progressbar(
            main_frame,
            mode='indeterminate',
            length=400
        )
        self.progress.pack(pady=(0, 20))
        self.progress.start(10)
        
        # Error details area (initially hidden)
        error_frame = ttk.LabelFrame(main_frame, text="Error Details", padding="10")
        error_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        
        self.error_text = scrolledtext.ScrolledText(
            error_frame,
            height=12,
            wrap=tk.WORD,
            state=tk.DISABLED,
            font=("Courier", 9)
        )
        self.error_text.pack(fill=tk.BOTH, expand=True)
        
        # Button frame
        button_frame = ttk.Frame(main_frame)
        button_frame.pack(fill=tk.X, pady=(10, 0))
        
        self.retry_button = ttk.Button(
            button_frame,
            text="Retry",
            command=self._retry,
            state=tk.DISABLED
        )
        self.retry_button.pack(side=tk.LEFT, padx=(0, 10))
        
        self.exit_button = ttk.Button(
            button_frame,
            text="Exit",
            command=self.root.quit
        )
        self.exit_button.pack(side=tk.RIGHT)
    
    def _update_status(self, message: str):
        """Update status message."""
        self.status_var.set(message)
        self.root.update_idletasks()
    
    def _show_error(self, error_details: str):
        """Show error details."""
        self.error_details = error_details
        self.error_text.config(state=tk.NORMAL)
        self.error_text.delete("1.0", tk.END)
        self.error_text.insert("1.0", error_details)
        self.error_text.config(state=tk.DISABLED)
        self.progress.stop()
        self.retry_button.config(state=tk.NORMAL)
    
    def _retry(self):
        """Retry proxy check/startup."""
        self.retry_button.config(state=tk.DISABLED)
        self.error_text.config(state=tk.NORMAL)
        self.error_text.delete("1.0", tk.END)
        self.error_text.config(state=tk.DISABLED)
        self.progress.start(10)
        self._start_proxy_check()
    
    def _start_proxy_check(self):
        """Start proxy check in background thread."""
        thread = threading.Thread(target=self._check_and_start_proxy, daemon=True)
        thread.start()
    
    def _check_and_start_proxy(self):
        """Check proxy health and start if needed."""
        try:
            # Step 1: Check if proxy is already running
            self._update_status("Checking if LiteLLM proxy is running...")
            time.sleep(0.5)  # Brief delay for UI update
            
            is_running, error_msg = self._check_proxy_health()
            
            if is_running:
                self._update_status("LiteLLM proxy is running. Proceeding to application...")
                time.sleep(1)
                self._proceed_to_app()
                return
            
            # Step 2: Try to start proxy
            self._update_status("LiteLLM proxy not running. Attempting to start...")
            time.sleep(0.5)
            
            success, error_details = self._start_proxy_process()
            
            if success:
                # Step 3: Wait for proxy to be ready
                self._update_status("Waiting for proxy to be ready...")
                ready, error_msg = self._wait_for_proxy_ready(max_wait=30)
                
                if ready:
                    self._update_status("LiteLLM proxy is ready. Proceeding to application...")
                    time.sleep(1)
                    self._proceed_to_app()
                    return
                else:
                    error_details = f"Proxy started but failed to become ready:\n{error_msg}\n\n{error_details}"
            
            # If we get here, something failed
            debug_info = self._gather_debug_info(error_details)
            self._show_error(debug_info)
            self._update_status("Failed to start LiteLLM proxy. See error details below.")
            
        except Exception as e:
            error_details = f"Unexpected error: {str(e)}\n\n{traceback.format_exc()}"
            debug_info = self._gather_debug_info(error_details)
            self._show_error(debug_info)
            self._update_status("An unexpected error occurred. See error details below.")
    
    def _check_proxy_health(self) -> Tuple[bool, str]:
        """Check if proxy is running and healthy."""
        try:
            # Try to connect to the proxy endpoint
            # LiteLLM proxy typically responds to /v1/models or root
            url = f"http://{self.proxy_host}:{self.proxy_port}/v1/models"
            req = Request(url)
            req.add_header("User-Agent", "AI-Question-Testing-App")
            req.add_header("Authorization", "Bearer dummy")  # LiteLLM may require auth header
            
            with urlopen(req, timeout=3) as response:
                # Any response means proxy is running
                return True, ""
        except HTTPError as e:
            # Even if not 200, if we get an HTTP response, proxy is running
            # 401/403 means proxy is running but auth failed (expected)
            if e.code in (401, 403, 404):
                return True, ""
            return False, f"Proxy returned status {e.code}"
        except URLError as e:
            return False, f"Connection error: {str(e)}"
        except Exception as e:
            return False, f"Error checking proxy: {str(e)}"
    
    def _start_proxy_process(self) -> Tuple[bool, str]:
        """Start LiteLLM proxy as a subprocess."""
        try:
            proxy_script = Path(__file__).parent / "start_litellm_proxy.py"
            
            if not proxy_script.exists():
                return False, f"Proxy script not found: {proxy_script}"
            
            # Start proxy process directly with litellm command
            # Don't pipe stdout/stderr to avoid blocking - let it write to console or log file
            creation_flags = 0
            if sys.platform == "win32":
                creation_flags = subprocess.CREATE_NO_WINDOW
            
            proxy_port = os.getenv("LITELLM_PROXY_PORT", "4000")
            proxy_host = os.getenv("LITELLM_PROXY_HOST", "0.0.0.0")
            
            # Start litellm using the CLI tool (litellm.exe on Windows)
            # Find the litellm executable in the virtual environment
            venv_scripts = Path(__file__).parent / ".venv" / "Scripts"
            if sys.platform == "win32":
                litellm_cmd = venv_scripts / "litellm.exe"
            else:
                litellm_cmd = venv_scripts / "litellm"
            
            # Use litellm CLI tool if available, otherwise use uvicorn
            if litellm_cmd.exists():
                cmd = [
                    str(litellm_cmd),
                    "--port", proxy_port,
                    "--host", proxy_host
                ]
            else:
                # Fallback to uvicorn to run the proxy server
                cmd = [
                    sys.executable, "-m", "uvicorn",
                    "litellm.proxy.proxy_server:app",
                    "--host", proxy_host,
                    "--port", proxy_port
                ]
            
            # Check if config file exists, add it if present
            config_path = Path(__file__).parent / ".litellm_config.yaml"
            if config_path.exists():
                cmd.extend(["--config", str(config_path)])
            
            # Start process with log file to capture output
            # Use a log file instead of PIPE to avoid blocking issues
            log_file = Path(__file__).parent / "litellm_proxy.log"
            log_handle = None
            try:
                log_handle = open(log_file, 'w', encoding='utf-8', buffering=1, errors='replace')  # Line buffered, replace invalid chars
            except Exception as e:
                # If we can't create log file, use DEVNULL
                log_handle = subprocess.DEVNULL
            
            # Set up environment with UTF-8 encoding
            env = os.environ.copy()
            env['PYTHONIOENCODING'] = 'utf-8'
            env['PYTHONUTF8'] = '1'
            
            self.proxy_process = subprocess.Popen(
                cmd,
                stdout=log_handle,
                stderr=subprocess.STDOUT,  # Redirect stderr to stdout
                creationflags=creation_flags,
                cwd=Path(__file__).parent,
                env=env,  # Pass environment variables with UTF-8 settings
                bufsize=0  # Unbuffered
            )
            
            # Close log handle if we opened it (process has its own reference)
            if log_handle and log_handle != subprocess.DEVNULL:
                try:
                    log_handle.close()
                except Exception:
                    pass
            
            # Give it a moment to start
            time.sleep(3)
            
            # Check if process is still running
            if self.proxy_process.poll() is not None:
                # Process exited immediately
                error_msg = f"Proxy process exited with code {self.proxy_process.returncode}\n"
                # Try to read log file if it exists
                if log_file.exists():
                    try:
                        with open(log_file, 'r', encoding='utf-8') as f:
                            log_content = f.read()
                            if log_content:
                                error_msg += f"Log output:\n{log_content}\n"
                    except Exception:
                        pass
                return False, error_msg
            
            return True, ""
            
        except FileNotFoundError:
            return False, "Python executable not found. Please ensure Python is in your PATH."
        except Exception as e:
            return False, f"Failed to start proxy process: {str(e)}\n{traceback.format_exc()}"
    
    def _wait_for_proxy_ready(self, max_wait: int = 30) -> Tuple[bool, str]:
        """Wait for proxy to become ready with exponential backoff."""
        start_time = time.time()
        wait_time = 0.5
        
        while time.time() - start_time < max_wait:
            is_running, error_msg = self._check_proxy_health()
            if is_running:
                return True, ""
            
            time.sleep(wait_time)
            wait_time = min(wait_time * 1.5, 2.0)  # Exponential backoff, max 2 seconds
        
        return False, f"Timeout after {max_wait} seconds. Proxy did not become ready."
    
    def _gather_debug_info(self, error_details: str) -> str:
        """Gather comprehensive debug information."""
        debug_info = []
        debug_info.append("=" * 70)
        debug_info.append("LITELLM PROXY STARTUP ERROR")
        debug_info.append("=" * 70)
        debug_info.append("")
        debug_info.append("ERROR DETAILS:")
        debug_info.append("-" * 70)
        debug_info.append(error_details)
        debug_info.append("")
        debug_info.append("SYSTEM INFORMATION:")
        debug_info.append("-" * 70)
        debug_info.append(f"Platform: {sys.platform}")
        debug_info.append(f"Python Version: {sys.version}")
        debug_info.append(f"Python Executable: {sys.executable}")
        debug_info.append("")
        
        # Check LiteLLM installation
        debug_info.append("LITELLM INSTALLATION:")
        debug_info.append("-" * 70)
        try:
            import importlib
            litellm = importlib.import_module("litellm")
            debug_info.append(f"LiteLLM installed: Yes")
            debug_info.append(f"LiteLLM version: {getattr(litellm, '__version__', 'Unknown')}")
        except ImportError:
            debug_info.append("LiteLLM installed: No")
            debug_info.append("Install with: pip install litellm[proxy]")
        debug_info.append("")
        
        # Check environment variables
        debug_info.append("ENVIRONMENT VARIABLES:")
        debug_info.append("-" * 70)
        api_keys = {
            "OPENAI_API_KEY": "OpenAI models",
            "GOOGLE_API_KEY": "Google Gemini models",
            "XAI_API_KEY": "xAI Grok models"
        }
        for key, description in api_keys.items():
            value = os.getenv(key)
            if value:
                masked_value = value[:8] + "..." if len(value) > 8 else "***"
                debug_info.append(f"{key}: Set ({masked_value}) - {description}")
            else:
                debug_info.append(f"{key}: Not set - {description}")
        debug_info.append("")
        debug_info.append(f"LITELLM_PROXY_PORT: {os.getenv('LITELLM_PROXY_PORT', '4000')} (default)")
        debug_info.append("")
        
        # Check port availability
        debug_info.append("PORT STATUS:")
        debug_info.append("-" * 70)
        try:
            import socket
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            result = sock.connect_ex((self.proxy_host, int(self.proxy_port)))
            sock.close()
            if result == 0:
                debug_info.append(f"Port {self.proxy_port} is in use (proxy may be running)")
            else:
                debug_info.append(f"Port {self.proxy_port} is available")
        except Exception as e:
            debug_info.append(f"Could not check port status: {str(e)}")
        debug_info.append("")
        
        # Process status
        if self.proxy_process:
            debug_info.append("PROXY PROCESS STATUS:")
            debug_info.append("-" * 70)
            debug_info.append(f"Process ID: {self.proxy_process.pid}")
            debug_info.append(f"Process running: {self.proxy_process.poll() is None}")
            if self.proxy_process.poll() is not None:
                debug_info.append(f"Exit code: {self.proxy_process.returncode}")
        debug_info.append("")
        
        # File paths
        debug_info.append("FILE PATHS:")
        debug_info.append("-" * 70)
        debug_info.append(f"App directory: {Path(__file__).parent}")
        proxy_script = Path(__file__).parent / "start_litellm_proxy.py"
        debug_info.append(f"Proxy script: {proxy_script}")
        debug_info.append(f"Proxy script exists: {proxy_script.exists()}")
        log_file = Path(__file__).parent / "litellm_proxy.log"
        debug_info.append(f"Proxy log file: {log_file}")
        debug_info.append(f"Log file exists: {log_file.exists()}")
        if log_file.exists():
            try:
                with open(log_file, 'r', encoding='utf-8') as f:
                    log_content = f.read()
                    if log_content:
                        debug_info.append(f"Log file content (last 500 chars):")
                        debug_info.append(log_content[-500:] if len(log_content) > 500 else log_content)
            except Exception as e:
                debug_info.append(f"Could not read log file: {str(e)}")
        debug_info.append("")
        
        debug_info.append("=" * 70)
        debug_info.append("TROUBLESHOOTING:")
        debug_info.append("-" * 70)
        debug_info.append("1. Ensure LiteLLM is installed: pip install litellm[proxy]")
        debug_info.append("2. Check that required API keys are set in .env file")
        debug_info.append("3. Try starting proxy manually: python start_litellm_proxy.py")
        debug_info.append("4. Check if port 4000 is already in use by another application")
        debug_info.append("5. Review the error details above for specific issues")
        debug_info.append("=" * 70)
        
        return "\n".join(debug_info)
    
    def _proceed_to_app(self):
        """Destroy loading screen and proceed to main application."""
        self.progress.stop()
        self.root.after(0, self._create_main_app)
    
    def _create_main_app(self):
        """Create and show main application."""
        # Destroy loading screen widgets
        for widget in self.root.winfo_children():
            widget.destroy()
        
        # Create main app
        app = QuestionTestingApp(self.root, self.proxy_process)
        self.root.title("AI Question-Based Sentiment Testing")
        self.root.geometry("900x800")
        self.root.resizable(True, True)
        
        # Center the window
        self.root.update_idletasks()
        x = (self.root.winfo_screenwidth() // 2) - (900 // 2)
        y = (self.root.winfo_screenheight() // 2) - (800 // 2)
        self.root.geometry(f"900x800+{x}+{y}")


class QuestionTestingApp:
    """Main application window for question-based testing."""
    
    def __init__(self, root, proxy_process=None):
        self.root = root
        self.proxy_process = proxy_process
        self.root.title("AI Question-Based Sentiment Testing")
        self.root.geometry("900x800")
        
        # Handle window close to cleanup proxy process
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        
        # Load model configurations
        self.models_config = self._load_models_config()
        
        # Variables
        self.customer_profile_var = tk.StringVar()
        self.question_var = tk.StringVar()
        self.key_brand_var = tk.StringVar()
        self.customer_model_var = tk.StringVar()
        self.num_reruns_var = tk.StringVar(value="1")
        self.selected_answer_models = []
        
        # Create UI
        self._create_ui()
    
    def _load_models_config(self) -> Dict[str, Any]:
        """Load models configuration from JSON file."""
        config_path = Path(__file__).parent / "config" / "models.json"
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            messagebox.showerror(
                "Error",
                f"Configuration file not found: {config_path}\n"
                "Please ensure config/models.json exists."
            )
            return {"customer_models": [], "answer_models": []}
        except json.JSONDecodeError:
            messagebox.showerror(
                "Error",
                f"Invalid JSON in configuration file: {config_path}"
            )
            return {"customer_models": [], "answer_models": []}
    
    def _create_ui(self):
        """Create the user interface."""
        # Main container with padding
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        
        row = 0
        
        # Customer Profile Section
        ttk.Label(main_frame, text="Customer Profile:", font=("Arial", 10, "bold")).grid(
            row=row, column=0, columnspan=2, sticky=tk.W, pady=(0, 5)
        )
        row += 1
        
        customer_profile_text = scrolledtext.ScrolledText(
            main_frame, height=4, width=70, wrap=tk.WORD
        )
        customer_profile_text.grid(row=row, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 10))
        self.customer_profile_text = customer_profile_text
        row += 1
        
        # Question Section (replaces Scenario)
        ttk.Label(main_frame, text="Question:", font=("Arial", 10, "bold")).grid(
            row=row, column=0, columnspan=2, sticky=tk.W, pady=(0, 5)
        )
        row += 1
        
        question_text = scrolledtext.ScrolledText(
            main_frame, height=4, width=70, wrap=tk.WORD
        )
        question_text.grid(row=row, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 10))
        self.question_text = question_text
        row += 1
        
        # Key Brand Section
        ttk.Label(main_frame, text="Key Brand:", font=("Arial", 10, "bold")).grid(
            row=row, column=0, sticky=tk.W, pady=(0, 5)
        )
        row += 1
        
        key_brand_entry = ttk.Entry(main_frame, textvariable=self.key_brand_var, width=50)
        key_brand_entry.grid(row=row, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 10))
        row += 1
        
        # Number of Re-runs Section
        ttk.Label(main_frame, text="Number of Re-runs:", font=("Arial", 10, "bold")).grid(
            row=row, column=0, sticky=tk.W, pady=(0, 5)
        )
        row += 1
        
        num_reruns_entry = ttk.Entry(main_frame, textvariable=self.num_reruns_var, width=10)
        num_reruns_entry.grid(row=row, column=0, sticky=tk.W, pady=(0, 10))
        row += 1
        
        # Customer AI Model Selection
        ttk.Label(main_frame, text="Customer AI Model:", font=("Arial", 10, "bold")).grid(
            row=row, column=0, sticky=tk.W, pady=(0, 5)
        )
        row += 1
        
        customer_models = [m["name"] for m in self.models_config.get("customer_models", [])]
        customer_model_combo = ttk.Combobox(
            main_frame,
            textvariable=self.customer_model_var,
            values=customer_models,
            state="readonly",
            width=47
        )
        if customer_models:
            customer_model_combo.current(0)
        customer_model_combo.grid(row=row, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 10))
        row += 1
        
        # Answer Agents Selection
        ttk.Label(main_frame, text="Answer Agents (select multiple):", font=("Arial", 10, "bold")).grid(
            row=row, column=0, columnspan=2, sticky=tk.W, pady=(0, 5)
        )
        row += 1
        
        # Frame for checkboxes with scrollbar
        answer_agents_frame = ttk.Frame(main_frame)
        answer_agents_frame.grid(row=row, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(0, 10))
        
        # Canvas for scrollable area
        canvas = tk.Canvas(answer_agents_frame, height=150)
        scrollbar = ttk.Scrollbar(answer_agents_frame, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        # Create checkboxes for answer models
        self.answer_model_vars = {}
        answer_models = self.models_config.get("answer_models", [])
        for i, model in enumerate(answer_models):
            var = tk.BooleanVar()
            self.answer_model_vars[model["name"]] = var
            checkbox = ttk.Checkbutton(
                scrollable_frame,
                text=model["name"],
                variable=var
            )
            checkbox.grid(row=i, column=0, sticky=tk.W, padx=5, pady=2)
        
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        row += 1
        
        # Run Button
        run_button = ttk.Button(
            main_frame,
            text="Run Tests",
            command=self._run_tests,
            style="Accent.TButton"
        )
        run_button.grid(row=row, column=0, columnspan=2, pady=10)
        self.run_button = run_button
        row += 1
        
        # Results Display
        ttk.Label(main_frame, text="Results & Progress:", font=("Arial", 10, "bold")).grid(
            row=row, column=0, columnspan=2, sticky=tk.W, pady=(0, 5)
        )
        row += 1
        
        results_text = scrolledtext.ScrolledText(
            main_frame, height=15, width=70, wrap=tk.WORD, state=tk.DISABLED
        )
        results_text.grid(row=row, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(0, 10))
        self.results_text = results_text
        
        # Configure row weights for resizing
        main_frame.rowconfigure(row, weight=1)
    
    def _get_selected_answer_models(self) -> List[Dict[str, Any]]:
        """Get list of selected answer model configurations."""
        selected = []
        for model_name, var in self.answer_model_vars.items():
            if var.get():
                # Find the model config
                for model_config in self.models_config.get("answer_models", []):
                    if model_config["name"] == model_name:
                        selected.append(model_config)
                        break
        return selected
    
    def _get_customer_model_config(self) -> Optional[Dict[str, Any]]:
        """Get selected customer model configuration."""
        selected_name = self.customer_model_var.get()
        if not selected_name:
            return None
        
        for model_config in self.models_config.get("customer_models", []):
            if model_config["name"] == selected_name:
                return model_config
        return None
    
    def _log_message(self, message: str):
        """Append message to results text area."""
        self.results_text.config(state=tk.NORMAL)
        self.results_text.insert(tk.END, message + "\n")
        self.results_text.see(tk.END)
        self.results_text.config(state=tk.DISABLED)
        self.root.update_idletasks()
    
    def _run_tests(self):
        """Run the question-based sentiment tests."""
        # Validate inputs
        customer_profile = self.customer_profile_text.get("1.0", tk.END).strip()
        question = self.question_text.get("1.0", tk.END).strip()
        key_brand = self.key_brand_var.get().strip()
        num_reruns_str = self.num_reruns_var.get().strip()
        customer_model_config = self._get_customer_model_config()
        answer_model_configs = self._get_selected_answer_models()
        
        if not customer_profile:
            messagebox.showerror("Error", "Please enter a customer profile.")
            return
        
        if not question:
            messagebox.showerror("Error", "Please enter a question.")
            return
        
        if not key_brand:
            messagebox.showerror("Error", "Please enter a key brand.")
            return
        
        # Validate number of re-runs
        try:
            num_reruns = int(num_reruns_str)
            if num_reruns < 1:
                messagebox.showerror("Error", "Number of re-runs must be at least 1.")
                return
        except ValueError:
            messagebox.showerror("Error", "Number of re-runs must be a valid integer.")
            return
        
        if not customer_model_config:
            messagebox.showerror("Error", "Please select a customer AI model.")
            return
        
        if not answer_model_configs:
            messagebox.showerror("Error", "Please select at least one answer agent.")
            return
        
        # Disable run button
        self.run_button.config(state=tk.DISABLED)
        
        # Clear results
        self.results_text.config(state=tk.NORMAL)
        self.results_text.delete("1.0", tk.END)
        self.results_text.config(state=tk.DISABLED)
        
        # Run tests in separate thread to avoid blocking UI
        def run_in_thread():
            try:
                test_runner = QuestionTestRunner(
                    customer_profile=customer_profile,
                    question=question,
                    key_brand=key_brand,
                    customer_model_config=customer_model_config,
                    answer_model_configs=answer_model_configs,
                    num_reruns=num_reruns,
                    progress_callback=self._log_message,
                    enable_logging=True
                )
                
                results = test_runner.run()
                
                # Display final results summary
                self._log_message("\n" + "="*60)
                self._log_message("FINAL RESULTS SUMMARY")
                self._log_message("="*60)
                self._log_message(f"Timestamp: {results['timestamp']}")
                self._log_message(f"Question: {results['question']}")
                self._log_message(f"Key Brand: {results['key_brand']}")
                self._log_message(f"Customer Model: {results['customer_model']}")
                self._log_message(f"Number of Re-runs: {results['num_reruns']}")
                self._log_message("\nResults by Answer Agent:")
                
                for result in results['results']:
                    self._log_message(f"\n  {result['answer_agent']}:")
                    
                    # Display individual runs
                    self._log_message(f"    Individual Runs:")
                    for run in result['runs']:
                        run_num = run['run_number']
                        sentiment = run['sentiment']
                        positive_attrs = run['attributes'].get('positive', [])
                        negative_attrs = run['attributes'].get('negative', [])
                        
                        self._log_message(f"      Run {run_num}:")
                        self._log_message(f"        Sentiment: {sentiment}")
                        if positive_attrs:
                            self._log_message(f"        Positive attributes: {', '.join(positive_attrs)}")
                        if negative_attrs:
                            self._log_message(f"        Negative attributes: {', '.join(negative_attrs)}")
                    
                    # Display aggregated results
                    aggregated = result['aggregated']
                    self._log_message(f"    Aggregated Results:")
                    self._log_message(f"      All Sentiments: {', '.join(aggregated['sentiments'])}")
                    
                    # Display attribute frequencies
                    pos_attrs = aggregated['attributes']['positive']
                    neg_attrs = aggregated['attributes']['negative']
                    
                    if pos_attrs:
                        pos_freq_str = ", ".join([f"{word} ({count})" for word, count in sorted(pos_attrs.items(), key=lambda x: x[1], reverse=True)])
                        self._log_message(f"      Positive Attributes (frequency): {pos_freq_str}")
                    
                    if neg_attrs:
                        neg_freq_str = ", ".join([f"{word} ({count})" for word, count in sorted(neg_attrs.items(), key=lambda x: x[1], reverse=True)])
                        self._log_message(f"      Negative Attributes (frequency): {neg_freq_str}")
                
                self._log_message("\n" + "="*60)
                self._log_message("Results saved to: results/results_question.json")
                
            except Exception as e:
                self._log_message(f"\nERROR: {str(e)}")
                messagebox.showerror("Error", f"An error occurred:\n{str(e)}")
            finally:
                # Re-enable run button
                self.run_button.config(state=tk.NORMAL)
        
        thread = threading.Thread(target=run_in_thread, daemon=True)
        thread.start()
    
    def _on_close(self):
        """Handle window close event."""
        # Cleanup proxy process if we started it
        if self.proxy_process and self.proxy_process.poll() is None:
            try:
                self.proxy_process.terminate()
                # Give it a moment to terminate gracefully
                try:
                    self.proxy_process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.proxy_process.kill()
            except Exception:
                pass
        
        self.root.quit()
        self.root.destroy()


def main():
    """Main entry point."""
    root = tk.Tk()
    # Show loading screen first
    loading_screen = ProxyLoadingScreen(root)
    root.mainloop()


if __name__ == "__main__":
    main()

