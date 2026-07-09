# AI Prompt Tester Pro

Batch test, compare & optimize AI prompts across multiple models (OpenAI, Anthropic, Ollama).

## Features

- **Multi-Model Support**: Test prompts against GPT-4o, Claude 3, Ollama, and more
- **Batch Testing**: Run multiple prompts in parallel with configurable workers
- **Auto-Scoring**: Automatic clarity, accuracy, and token efficiency scoring
- **HTML Reports**: Beautiful comparison reports with color-coded scores
- **Export Formats**: HTML, JSON, CSV output formats
- **Parallel Execution**: ThreadPoolExecutor for fast batch processing

## Quick Start

```bash
# Install dependencies
pip install requests

# Set your API keys
export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."

# Run a single test
python prompt_tester.py -p "Write a haiku about coding" --models gpt-4o-mini

# Compare multiple models
python prompt_tester.py -p "Explain quantum computing" --models gpt-4o-mini,claude-3-sonnet

# Batch test with custom output
python prompt_tester.py -p "Summarize this;Translate to French;Write a poem" --models gpt-4o-mini --format html --output report.html
```

## Usage

```
python prompt_tester.py -p PROMPTS --models MODELS [options]

Options:
  -p, --prompts    Prompt(s) to test (semicolon-separated for multiple)
  --models         Comma-separated model list (default: gpt-4o-mini)
  --expected       Expected output for accuracy scoring
  --output         Output file path (default: report.html)
  --format         Output format: html, json, csv (default: html)
  --workers        Max parallel workers (default: 5)
```

## Supported Models

| Provider | Models |
|----------|--------|
| OpenAI | gpt-4o, gpt-4o-mini, o1, o3 |
| Anthropic | claude-3-opus, claude-3-sonnet, claude-3-haiku |
| Ollama | Any local model (llama3, mistral, etc.) |

## Scoring System

- **Clarity**: Sentence structure and readability (0-1)
- **Accuracy**: Match against expected output (0-1)
- **Token Efficiency**: Characters per token ratio (0-1)
- **Overall**: Weighted composite score

## License

MIT License - See LICENSE file for details.

## Support

Questions? Open an issue or reach out via GitHub Discussions.
# ai-prompt-tester-pro
Batch test, compare &amp; optimize AI prompts across multiple models (OpenAI, Anthropic, Ollama)
