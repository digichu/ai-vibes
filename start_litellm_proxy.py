#!/usr/bin/env python
"""
Start LiteLLM proxy server for unified AI model access.

This script starts a LiteLLM proxy server that provides an OpenAI-compatible
API endpoint for accessing various LLM providers (OpenAI, Gemini, Grok, etc.).

The proxy server reads API keys from environment variables automatically.
"""

import os
import sys
import subprocess
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
env_path = Path(__file__).parent / ".env"
if env_path.exists():
    load_dotenv(env_path)
    print(f"Loaded environment variables from {env_path}")
else:
    print("Warning: .env file not found. Using system environment variables.")

# Check for required API keys
required_keys = {
    "OPENAI_API_KEY": "OpenAI models (GPT-4, GPT-3.5, etc.)",
    "GOOGLE_API_KEY": "Google Gemini models",
    "XAI_API_KEY": "xAI Grok models"
}

missing_keys = []
for key, description in required_keys.items():
    if not os.getenv(key):
        missing_keys.append(f"  - {key}: {description}")

if missing_keys:
    print("\nWarning: Some API keys are not set. Models requiring these keys will not work:")
    print("\n".join(missing_keys))
    print("\nYou can set them in your .env file or as environment variables.")
    # Only prompt for input if running interactively (not when started by app)
    if sys.stdin.isatty():
        response = input("\nContinue anyway? (y/n): ")
        if response.lower() != 'y':
            sys.exit(1)
    else:
        print("\nContinuing anyway (non-interactive mode)...")

# LiteLLM proxy configuration
proxy_port = os.getenv("LITELLM_PROXY_PORT", "4000")
proxy_host = os.getenv("LITELLM_PROXY_HOST", "0.0.0.0")

print(f"\nStarting LiteLLM proxy server on {proxy_host}:{proxy_port}")
print("The proxy provides an OpenAI-compatible API at http://localhost:4000")
print("\nSupported models will be available through the proxy.")
print("Press Ctrl+C to stop the server.\n")

# Start LiteLLM proxy
# LiteLLM automatically reads API keys from environment variables
try:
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
        # Fallback to uvicorn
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
    
    print(f"Running command: {' '.join(cmd)}\n")
    subprocess.run(cmd)
except KeyboardInterrupt:
    print("\n\nLiteLLM proxy server stopped.")
except FileNotFoundError:
    print("\nError: litellm module not found.")
    print("Please install it with: pip install litellm[proxy]")
    sys.exit(1)
except Exception as e:
    print(f"\nError starting LiteLLM proxy: {e}")
    sys.exit(1)

