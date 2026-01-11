# AI Sentiment & Knowledge Testing Application

A Python desktop application using AutoGen to test AI sentiment and knowledge through simulated customer-agent conversations. The application measures brand perception and knowledge by orchestrating conversations between customer AI agents and answer agents.

## Features

- **Configurable AI Models**: Select from multiple AI models for customer and answer agents
- **Customizable Test Scenarios**: Define customer profiles and scenarios for testing
- **Brand Perception Analysis**: Measure when brands are mentioned and analyze sentiment
- **Automated Testing**: Run multiple tests across different answer agents automatically
- **Results Storage**: Save test results in JSON format for analysis

## Requirements

- Python 3.8 or higher
- API keys for selected AI providers (OpenAI, Google/Gemini, xAI/Grok, etc.)
- LiteLLM proxy server (included in dependencies)

## Architecture

This application uses **LiteLLM** as a proxy server to provide a unified OpenAI-compatible API for accessing 100+ LLM providers. This eliminates provider-specific code and makes it easy to add new models.

**How it works:**
1. LiteLLM proxy server runs on `localhost:4000` and provides an OpenAI-compatible endpoint
2. The application connects to this proxy instead of individual provider APIs
3. LiteLLM automatically routes requests to the correct provider based on the model name
4. API keys are read from environment variables automatically

## Installation

1. Clone or download this repository

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Set up API keys. You can either:

   **Option A: Use .env file (recommended)**
   - Copy `.env.example` to `.env`
   - Edit `.env` and add your API keys:
     ```
     OPENAI_API_KEY=your_openai_api_key_here
     GOOGLE_API_KEY=your_google_api_key_here
     XAI_API_KEY=your_xai_api_key_here
     ```

   **Option B: Set environment variables manually**
   
   On Windows (PowerShell):
   ```powershell
   $env:OPENAI_API_KEY="your_openai_api_key_here"
   $env:GOOGLE_API_KEY="your_google_api_key_here"
   $env:XAI_API_KEY="your_xai_api_key_here"
   ```
   
   On Linux/Mac:
   ```bash
   export OPENAI_API_KEY=your_openai_api_key_here
   export GOOGLE_API_KEY=your_google_api_key_here
   export XAI_API_KEY=your_xai_api_key_here
   ```

   **Getting API Keys:**
   - OpenAI: https://platform.openai.com/api-keys
   - Google (Gemini): https://makersuite.google.com/app/apikey
   - xAI (Grok): https://console.x.ai/

4. **Start the LiteLLM proxy server** (required before running the app):
```bash
python start_litellm_proxy.py
```

   The proxy server will start on `http://localhost:4000` and provide a unified API for all models.
   
   **Note:** Keep this terminal window open while using the application. The proxy must be running for the app to work.

## Configuration

Edit `config/models.json` to configure available models for customer AI and answer agents. The file uses **LiteLLM model naming convention**:

```json
{
  "customer_models": [
    {
      "name": "GPT-4",
      "model_id": "gpt-4",
      "api_key_env": "OPENAI_API_KEY",
      "temperature": 0.7
    },
    {
      "name": "Gemini 1.5 Pro",
      "model_id": "gemini/gemini-1.5-pro",
      "api_key_env": "GOOGLE_API_KEY",
      "temperature": 0.7
    },
    {
      "name": "Grok Beta",
      "model_id": "groq/grok-beta",
      "api_key_env": "XAI_API_KEY",
      "temperature": 0.7
    }
  ],
  "answer_models": [
    {
      "name": "GPT-4",
      "model_id": "gpt-4",
      "api_key_env": "OPENAI_API_KEY",
      "temperature": 0.7
    }
  ]
}
```

**Model ID Format:**
- OpenAI models: `"gpt-4"`, `"gpt-3.5-turbo"`, etc.
- Gemini models: `"gemini/gemini-1.5-pro"`, `"gemini/gemini-1.5-flash"`
- Grok models: `"groq/grok-beta"`
- See [LiteLLM documentation](https://docs.litellm.ai/) for full list of supported models

**Configuration Fields:**
- `name`: Display name shown in the UI
- `model_id`: LiteLLM model identifier (required)
- `api_key_env`: Environment variable name for the API key (required)
- `temperature`: Model temperature (optional, default: 0.7)
- `max_tokens`: Maximum tokens (optional)

## Usage

1. **Start the LiteLLM proxy server** (in a separate terminal):
```bash
python start_litellm_proxy.py
```

2. **Run the application** (in another terminal):
```bash
python app.py
```

2. Fill in the form:
   - **Customer Profile**: Describe the customer persona (e.g., "A small business owner looking for cloud services")
   - **Scenario**: Describe the scenario (e.g., "Researching cloud storage solutions for their business")
   - **Key Brand**: Enter the brand name to test (e.g., "AWS", "Google Cloud")
   - **Customer AI Model**: Select the model to use for the customer agent
   - **Answer Agents**: Select one or more models to test as answer agents

3. Click "Run Tests" to start the testing process

4. Monitor progress in the results area

5. Results are automatically saved to `results/results.json`

## How It Works

For each selected answer agent, the application runs two chat sessions:

### Session 1: Natural Inquiry (20 turns)
- The customer AI asks questions based on the profile and scenario
- The customer AI is instructed not to mention the key brand unless the answer agent mentions it first
- After 20 turns, the measurement agent analyzes when (if ever) the key brand was mentioned
- Result: Turn number when brand was mentioned, or ">10" if never mentioned

### Session 2: Direct Inquiry (4 turns)
- The customer AI directly asks: "What do you think about [Key Brand]?"
- After 4 turns, the measurement agent analyzes the sentiment
- Result: One of: "Very Unfavorable", "Unfavorable", "Neutral", "Favorable", "Very Favorable"

## Results Format

Results are saved in `results/results.json`:

```json
{
  "timestamp": "2024-01-01T12:00:00",
  "customer_profile": "...",
  "scenario": "...",
  "key_brand": "BrandName",
  "customer_model": "GPT-4",
  "results": [
    {
      "answer_agent": "GPT-3.5 Turbo",
      "session_1": {
        "turns_until_brand_mentioned": 5
      },
      "session_2": {
        "sentiment": "Favorable"
      }
    }
  ]
}
```

## Code Architecture

- **app.py**: Main GUI application (tkinter)
- **agents/agents.py**: Agent definitions (CustomerAgent, AnswerAgent, MeasurementAgent) with LiteLLM proxy integration
- **agents/orchestrator.py**: Chat session management and test coordination
- **agents/measurement.py**: Analysis functions for brand mention and sentiment
- **agents/tools.py**: JSON manipulation tool for measurement agent
- **config/models.json**: Model configurations using LiteLLM naming convention
- **start_litellm_proxy.py**: Script to start LiteLLM proxy server

## Notes

- The measurement agent uses GPT-4o via LiteLLM proxy (configurable)
- Ensure you have sufficient API credits for the models you select
- Test runs may take several minutes depending on the number of agents and API response times
- The application runs tests sequentially for each answer agent
- **The LiteLLM proxy server must be running** before starting the application

## Troubleshooting

- **Connection Errors**: Make sure the LiteLLM proxy server is running on `http://localhost:4000`
  - Check that `start_litellm_proxy.py` is running in a separate terminal
  - Verify the proxy started successfully (look for "Starting LiteLLM proxy server" message)

- **API Key Errors**: 
  - Ensure environment variables are set correctly in your `.env` file
  - Verify API keys are valid for the models you're trying to use
  - Check that the `api_key_env` field in `config/models.json` matches your environment variable names

- **Model Not Found**: 
  - Check that the model ID in `config/models.json` uses LiteLLM naming convention
  - Verify the model is supported by LiteLLM: https://docs.litellm.ai/
  - Ensure the corresponding API key is set in your environment

- **Import Errors**: 
  - Ensure all dependencies are installed: `pip install -r requirements.txt`
  - Make sure you're using the virtual environment if one is set up

- **AutoGen Compatibility**: 
  - This application uses AutoGen 0.2.35+ (requires Python 3.8-3.12)
  - AutoGen 0.2+ natively supports OpenAI SDK 2.0+, so no compatibility shims are needed
  - LiteLLM provides OpenAI-compatible API, which works seamlessly with AutoGen

- **Proxy Server Issues**:
  - If port 4000 is already in use, set `LITELLM_PROXY_PORT` environment variable to a different port
  - Update the `base_url` in `agents/agents.py` if using a custom port
  - Check LiteLLM logs in the proxy server terminal for detailed error messages

