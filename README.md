# AI Translator Agent

Lightweight agent built with the OpenAI Agents SDK to translate text between languages, with CLI and programmatic interfaces for batch/streaming workflows.

## Features
- Translate text between configurable source and target languages
- CLI for single-shot and file-based translation
- Programmatic Python API for integration into pipelines
- Configurable model, temperature and chunking for large inputs
- Simple plugin points for custom preprocess/postprocess

## Repository layout
- README.md — this file  
- src/ai_translator_agent/  
    - main.py — CLI entrypoint  
    - agent.py — agent orchestration using the OpenAI Agents SDK  
    - translator.py — translation logic and chunking  
    - config.py — environment/config helpers  
- requirements.txt  
- examples/ — usage examples and sample inputs  
- tests/ — unit tests

## Requirements
- Python 3.10+
- pip
- An OpenAI API key (or other supported LLM provider key if enabled)

## Installation
1. Clone the repo:
     git clone <repo-url>
     cd ai_translator_agent
2. Create and activate a virtual environment:
     python -m venv .venv
     source .venv/bin/activate  # macOS/Linux
     .venv\Scripts\activate     # Windows
3. Install dependencies:
     pip install -r requirements.txt

## Configuration
Create a .env file or export environment variables:
- OPENAI_API_KEY — your API key
- SOURCE_LANG — default source language (e.g., en)
- TARGET_LANG — default target language (e.g., es)
- MODEL — model id to use (optional)
- TEMPERATURE — optional float (e.g., 0.0)

Example `.env`:
OPENAI_API_KEY=sk-...
SOURCE_LANG=en
TARGET_LANG=es
MODEL=gpt-4o-mini
TEMPERATURE=0.0

## Usage

CLI
- Translate a single string:
    python -m ai_translator_agent.main --text "Hello world" --target-lang es
- Translate an input file to an output file:
    python -m ai_translator_agent.main --input-file examples/input.txt --output-file examples/output.txt

Programmatic
- Basic usage:
    from ai_translator_agent.translator import Translator
    t = Translator(api_key="...", model="gpt-4o-mini", source="en", target="fr")
    out = t.translate("This is a sample sentence.")
    print(out)

Batch / streaming
- The agent supports chunking large texts and streaming partial results — see translator.py for chunk-size and concurrency knobs.

## Development
- Run tests:
    pytest
- Lint/format:
    black src/ tests/
    ruff check src/ tests/

## Contributing
- Open an issue for feature requests or bugs.
- Fork, create a feature branch, add tests, and open a PR.

## Security & Privacy
- Do not commit secrets. Use environment variables or a secrets manager.
- Be mindful of sending sensitive text to third-party APIs.

## License
Specify your license in LICENSE (e.g., MIT).

If you need a tailored README with exact command examples based on the repository contents, run a quick repo scan and I will generate a more specific version.