# Waveperf

A benchmarking toolkit for STT (Speech-to-Text) and TTS (Text-to-Speech) service providers. Measure throughput, latency, and Real-Time Factor (RTF) with minimal overhead.

## Features

- **Minimal Overhead**: Efficient async implementation for accurate measurements
- **Multiple Services**: Support for STT and TTS benchmarking
- **Concurrent Requests**: Configurable concurrency for load testing
- **Rich Metrics**: RTF, latency percentiles (P50/P90/P99), throughput, and more
- **Flexible Datasets**: Use local audio files or HuggingFace datasets
- **OpenAI Compatible**: Works with OpenAI API and compatible endpoints

## Installation

### Using uv (Recommended)

```bash
# Clone or navigate to the Waveperf directory
cd Waveperf

# Install with uv
uv pip install -e .

# Or create a virtual environment and install
uv venv
source .venv/bin/activate
uv pip install -e .
```

### Using pip

```bash
pip install -e .
```

## Quick Start

### Set up your API key

```bash
export OPENAI_API_KEY="your-api-key"
```

### Benchmark STT (Speech-to-Text)

```bash
# Using local audio files
waveperf bench --service stt --model whisper-1 --dataset ./audio_files/ --num-requests 50

# Using HuggingFace dataset
waveperf bench --service stt --model whisper-1 --dataset mozilla-foundation/common_voice_11_0:en:test --num-requests 100

# With concurrency
waveperf bench --service stt --model whisper-1 --dataset ./audio/ --concurrency 4 --num-requests 100
```

### Benchmark TTS (Text-to-Speech)

```bash
# Basic TTS benchmark
waveperf bench --service tts --model tts-1 --num-requests 50

# With different voice
waveperf bench --service tts --model tts-1 --voice nova --num-requests 100

# With concurrency
waveperf bench --service tts --model tts-1 --concurrency 8 --num-requests 200
```

### Save Results

```bash
waveperf bench --service stt --model whisper-1 --dataset ./audio/ --save-output results.json
```

## CLI Reference

```
waveperf bench [OPTIONS]

Options:
  --client [openai]      Client to use (default: openai)
  --service [stt|tts]    Service type to benchmark (required)
  --model TEXT           Model name, e.g., whisper-1, tts-1 (required)
  --concurrency INTEGER  Number of concurrent requests (default: 1)
  --dataset TEXT         Dataset path (local dir, file, or HuggingFace dataset)
  --num-requests INTEGER Total number of requests (default: 100)
  --save-output TEXT     Path to save results JSON
  --warmup-runs INTEGER  Number of warmup requests (default: 3)
  --base-url TEXT        Base URL for API (overrides default)
  --api-key TEXT         API key (defaults to OPENAI_API_KEY env var)
  --voice TEXT           Voice for TTS (default: alloy)
  --language TEXT        Language code for STT (e.g., en, hi)
  --help                 Show this message and exit
```

## Output Metrics

| Metric | Description |
|--------|-------------|
| **Total Requests** | Total number of benchmark requests |
| **Passed Requests** | Number of successful requests |
| **Failed Requests** | Number of failed requests |
| **Total Audio Duration** | Sum of audio duration (transcribed/generated) |
| **Total Time** | Total benchmark execution time |
| **RTF** | Real-Time Factor (processing time / audio duration) |
| **Throughput** | Requests per second |
| **Avg Latency** | Average request latency |
| **P50/P90/P99 Latency** | Latency percentiles |
| **Min/Max Latency** | Latency range |

### Understanding RTF

- **RTF < 1**: Faster than real-time (good)
- **RTF = 1**: Real-time processing
- **RTF > 1**: Slower than real-time

## Dataset Formats

### Local Directory

Point to a directory containing audio files:

```bash
waveperf bench --service stt --model whisper-1 --dataset ./my_audio_files/
```

Supported formats: `.wav`, `.mp3`, `.flac`, `.ogg`, `.m4a`

### HuggingFace Dataset

Use the format `dataset_name:config:split`:

```bash
# Common Voice dataset (English, test split)
waveperf bench --service stt --model whisper-1 --dataset mozilla-foundation/common_voice_11_0:en:test

# LibriSpeech
waveperf bench --service stt --model whisper-1 --dataset librispeech_asr:clean:test
```

### Text File (for TTS)

Provide a text file with one sentence per line:

```bash
waveperf bench --service tts --model tts-1 --dataset ./sentences.txt
```

## Using with OpenAI-Compatible APIs

```bash
# Custom endpoint
waveperf bench --service stt --model whisper-1 \
  --base-url http://localhost:8000/v1 \
  --api-key local-key \
  --dataset ./audio/

# Groq
waveperf bench --service stt --model whisper-large-v3 \
  --base-url https://api.groq.com/openai/v1 \
  --api-key $GROQ_API_KEY \
  --dataset ./audio/
```

## Example Output

```
┏━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━┓
┃ Metric               ┃          Value ┃
┡━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━┩
│ Total Requests       │            100 │
│ Passed Requests      │             98 │
│ Failed Requests      │              2 │
│ ──────────────────── │ ─────────────── │
│ Total Audio Duration │        312.45 s│
│ Total Time           │         45.23 s│
│ ──────────────────── │ ─────────────── │
│ RTF (Real-Time Factor│         0.1448 │
│ Throughput           │      2.17 req/s│
│ ──────────────────── │ ─────────────── │
│ Avg Latency          │       452.30 ms│
│ P50 Latency          │       425.00 ms│
│ P90 Latency          │       612.00 ms│
│ P99 Latency          │       845.00 ms│
│ Min Latency          │       198.00 ms│
│ Max Latency          │       923.00 ms│
└──────────────────────┴────────────────┘
```

## Programmatic Usage

```python
import asyncio
from waveperf.benchmark import run_benchmark
from waveperf.models import BenchmarkConfig, ClientType, ServiceType

config = BenchmarkConfig(
    client=ClientType.OPENAI,
    service=ServiceType.STT,
    model="whisper-1",
    concurrency=4,
    num_requests=50,
    dataset="./audio_files/",
)

metrics = asyncio.run(run_benchmark(config))
print(f"RTF: {metrics.rtf:.4f}")
print(f"Throughput: {metrics.throughput:.2f} req/s")
```

## Development

```bash
# Install dev dependencies
uv pip install -e ".[dev]"

# Run tests
pytest

# Lint
ruff check .
```

## License

MIT License
