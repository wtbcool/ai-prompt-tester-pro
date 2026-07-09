#!/usr/bin/env python3
"""
AI Prompt Tester Pro
Batch test, compare & optimize AI prompts across multiple models.

Usage:
    python prompt_tester.py --prompts prompts.txt --models gpt-4o,claude-3-sonnet --task "Summarize this article"
    python prompt_tester.py -p "Write a haiku about coding" --models gpt-4o-mini --compare

Author: AI Prompt Tester Pro
Version: 1.0.0
License: MIT (core) / Commercial (premium)
"""

import argparse
import json
import os
import time
import hashlib
import difflib
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field, asdict
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    import requests
except ImportError:
    requests = None


@dataclass
class PromptResult:
    prompt: str
    model: str
    output: str
    latency_ms: float
    tokens_used: int = 0
    score_clarity: float = 0.0
    score_accuracy: float = 0.0
    score_token_efficiency: float = 0.0
    score_overall: float = 0.0
    error: Optional[str] = None

    def to_dict(self) -> Dict:
        return asdict(self)


class AIModelClient:
    """Unified client for OpenAI, Anthropic, and Ollama models."""

    def __init__(self, model: str):
        self.model = model
        if model.startswith("gpt") or model.startswith("o1") or model.startswith("o3"):
            self.provider = "openai"
            self.api_key = os.environ.get("OPENAI_API_KEY", "")
            self.base_url = "https://api.openai.com/v1/chat/completions"
        elif model.startswith("claude"):
            self.provider = "anthropic"
            self.api_key = os.environ.get("ANTHROPIC_API_KEY", "")
            self.base_url = "https://api.anthropic.com/v1/messages"
        else:
            self.provider = "ollama"
            self.api_key = ""
            self.base_url = "http://127.0.0.1:11434/api/generate"

    def generate(self, prompt: str, temperature: float = 0.7, max_tokens: int = 1000) -> Tuple[str, int, float]:
        """Returns (output, tokens_used, latency_ms)"""
        start = time.time()
        
        if self.provider == "openai":
            return self._call_openai(prompt, temperature, max_tokens)
        elif self.provider == "anthropic":
            return self._call_anthropic(prompt, temperature, max_tokens)
        else:
            return self._call_ollama(prompt, temperature, max_tokens)

    def _call_openai(self, prompt: str, temperature: float, max_tokens: int) -> Tuple[str, int, float]:
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        data = {"model": self.model, "messages": [{"role": "user", "content": prompt}], "temperature": temperature, "max_tokens": max_tokens}
        resp = requests.post(self.base_url, headers=headers, json=data, timeout=60)
        resp.raise_for_status()
        result = resp.json()
        output = result["choices"][0]["message"]["content"]
        tokens = result.get("usage", {}).get("total_tokens", 0)
        return output, tokens, (time.time() - start) * 1000

    def _call_anthropic(self, prompt: str, temperature: float, max_tokens: int) -> Tuple[str, int, float]:
        headers = {"x-api-key": self.api_key, "Content-Type": "application/json", "anthropic-version": "2023-06-01"}
        data = {"model": self.model, "max_tokens": max_tokens, "messages": [{"role": "user", "content": prompt}], "temperature": temperature}
        resp = requests.post(self.base_url, headers=headers, json=data, timeout=60)
        resp.raise_for_status()
        result = resp.json()
        output = result["content"][0]["text"]
        tokens = result.get("usage", {}).get("input_tokens", 0) + result.get("usage", {}).get("output_tokens", 0)
        return output, tokens, (time.time() - start) * 1000

    def _call_ollama(self, prompt: str, temperature: float, max_tokens: int) -> Tuple[str, int, float]:
        data = {"model": self.model, "prompt": prompt, "stream": False, "options": {"temperature": temperature}}
        resp = requests.post(self.base_url, json=data, timeout=120)
        resp.raise_for_status()
        result = resp.json()
        output = result.get("response", "")
        tokens = result.get("eval_count", 0) + result.get("prompt_eval_count", 0)
        return output, tokens, (time.time() - start) * 1000


def score_clarity(text: str) -> float:
    """Score clarity based on sentence structure and length."""
    sentences = text.split('.')
    avg_len = sum(len(s.strip()) for s in sentences) / max(len(sentences), 1)
    if avg_len < 50:
        return 0.9
    elif avg_len < 100:
        return 0.7
    else:
        return 0.5


def score_accuracy(output: str, expected: Optional[str]) -> float:
    """Score accuracy by comparing with expected output."""
    if not expected:
        return 0.5
    output_lower = output.lower().strip()
    expected_lower = expected.lower().strip()
    if expected_lower in output_lower or output_lower in expected_lower:
        return 0.9
    sm = difflib.SequenceMatcher(None, output_lower, expected_lower)
    return sm.ratio()


def score_token_efficiency(output: str, tokens_used: int) -> float:
    """Score token efficiency."""
    if tokens_used == 0:
        return 0.5
    chars_per_token = len(output) / max(tokens_used, 1)
    if chars_per_token > 3:
        return 0.9
    elif chars_per_token > 2:
        return 0.7
    return 0.5


def test_single_prompt(client: AIModelClient, prompt: str, expected: Optional[str] = None) -> PromptResult:
    """Test a single prompt and return results."""
    try:
        output, tokens, latency = client.generate(prompt)
        s_clarity = score_clarity(output)
        s_accuracy = score_accuracy(output, expected)
        s_efficiency = score_token_efficiency(output, tokens)
        s_overall = (s_clarity * 0.3 + s_accuracy * 0.4 + s_efficiency * 0.3)
        
        return PromptResult(
            prompt=prompt,
            model=client.model,
            output=output,
            latency_ms=latency,
            tokens_used=tokens,
            score_clarity=s_clarity,
            score_accuracy=s_accuracy,
            score_token_efficiency=s_efficiency,
            score_overall=s_overall
        )
    except Exception as e:
        return PromptResult(
            prompt=prompt,
            model=client.model,
            output="",
            latency_ms=0,
            error=str(e)
        )


def batch_test_prompts(prompts: List[str], models: List[str], expected: Optional[str] = None, max_workers: int = 5) -> List[PromptResult]:
    """Batch test prompts across multiple models."""
    results = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = []
        for prompt in prompts:
            for model in models:
                client = AIModelClient(model)
                future = executor.submit(test_single_prompt, client, prompt, expected)
                futures.append(future)
        
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
    
    return results


def generate_html_report(results: List[PromptResult], output_path: str):
    """Generate an HTML report from results."""
    html = """<!DOCTYPE html>
<html>
<head><title>AI Prompt Test Report</title>
<style>
body{font-family:Arial,sans-serif;margin:40px;background:#f5f5f5}
table{width:100%;border-collapse:collapse;background:white}
th,td{padding:12px;text-align:left;border-bottom:1px solid #ddd}
th{background:#333;color:white}
tr:hover{background:#f9f9f9}
.score-high{color:green;font-weight:bold}
.score-mid{color:orange;font-weight:bold}
.score-low{color:red;font-weight:bold}
</style>
</head>
<body>
<h1>AI Prompt Test Report</h1>
<table>
<tr><th>Prompt</th><th>Model</th><th>Score</th><th>Tokens</th><th>Latency(ms)</th><th>Output Preview</th></tr>
"""
    
    for r in sorted(results, key=lambda x: x.score_overall, reverse=True):
        score_class = "score-high" if r.score_overall >= 0.8 else ("score-mid" if r.score_overall >= 0.6 else "score-low")
        preview = r.output[:100] + "..." if len(r.output) > 100 else r.output
        html += f"<tr><td>{r.prompt[:50]}</td><td>{r.model}</td><td class='{score_class}'>{r.score_overall:.2f}</td><td>{r.tokens_used}</td><td>{r.latency_ms:.0f}</td><td>{preview}</td></tr>\n"
    
    html += "</table></body></html>"
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html)
    print(f"Report saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="AI Prompt Tester Pro")
    parser.add_argument("-p", "--prompts", required=True, help="Prompt(s) to test")
    parser.add_argument("--models", default="gpt-4o-mini", help="Comma-separated model list")
    parser.add_argument("--expected", help="Expected output for accuracy scoring")
    parser.add_argument("--output", default="report.html", help="Output file path")
    parser.add_argument("--format", default="html", choices=["html", "json", "csv"], help="Output format")
    parser.add_argument("--workers", type=int, default=5, help="Max parallel workers")
    
    args = parser.parse_args()
    
    prompts = [p.strip() for p in args.prompts.split(";")]
    models = [m.strip() for m in args.models.split(",")]
    
    print(f"Testing {len(prompts)} prompt(s) across {len(models)} model(s)...")
    results = batch_test_prompts(prompts, models, args.expected, args.workers)
    
    if args.format == "html":
        generate_html_report(results, args.output)
    elif args.format == "json":
        import csv
        with open(args.output, 'w') as f:
            json.dump([r.to_dict() for r in results], f, indent=2)
        print(f"JSON report saved to {args.output}")
    else:
        import csv
        with open(args.output, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["Prompt", "Model", "Score", "Tokens", "Latency", "Output"])
            for r in results:
                writer.writerow([r.prompt, r.model, r.score_overall, r.tokens_used, r.latency_ms, r.output[:200]])
        print(f"CSV report saved to {args.output}")


if __name__ == "__main__":
    main()
