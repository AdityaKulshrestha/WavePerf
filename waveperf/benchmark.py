"""Core benchmark runner for Waveperf."""

import asyncio
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from rich.table import Table

from waveperf.clients.base import BaseClient
from waveperf.clients.openai_client import OpenAIClient
from waveperf.metrics import compute_metrics
from waveperf.models import BenchmarkConfig, BenchmarkMetrics, ClientType, RequestResult, ServiceType
from waveperf.utils import generate_tts_samples, load_dataset_samples

console = Console()


def get_client(config: BenchmarkConfig) -> BaseClient:
    """Get the appropriate client based on configuration.
    
    Args:
        config: Benchmark configuration
        
    Returns:
        Initialized client instance
    """
    if config.client == ClientType.OPENAI:
        return OpenAIClient(
            model=config.model,
            base_url=config.base_url,
            api_key=config.api_key,
            **config.extra_params,
        )
    else:
        raise ValueError(f"Unsupported client type: {config.client}")


async def run_stt_request(
    client: BaseClient,
    audio_path: str,
    semaphore: asyncio.Semaphore,
) -> RequestResult:
    """Run a single STT request.
    
    Args:
        client: The client to use
        audio_path: Path to audio file
        semaphore: Concurrency semaphore
        
    Returns:
        Request result
    """
    async with semaphore:
        return await client.transcribe(audio_path)


async def run_tts_request(
    client: BaseClient,
    text: str,
    output_path: str,
    semaphore: asyncio.Semaphore,
) -> RequestResult:
    """Run a single TTS request.
    
    Args:
        client: The client to use
        text: Text to synthesize
        output_path: Path to save audio
        semaphore: Concurrency semaphore
        
    Returns:
        Request result
    """
    async with semaphore:
        return await client.synthesize(text, output_path)


async def run_warmup(
    client: BaseClient,
    config: BenchmarkConfig,
    samples: list[dict[str, Any]],
) -> None:
    """Run warmup requests.
    
    Args:
        client: The client to use
        config: Benchmark configuration
        samples: Sample data
    """
    if config.warmup_runs <= 0:
        return
    
    console.print(f"[yellow]Running {config.warmup_runs} warmup requests...[/yellow]")
    
    semaphore = asyncio.Semaphore(1)  # Sequential warmup
    
    for i in range(min(config.warmup_runs, len(samples))):
        sample = samples[i]
        
        if config.service == ServiceType.STT:
            await run_stt_request(client, sample["audio_path"], semaphore)
        else:
            temp_path = tempfile.mktemp(suffix=".mp3")
            await run_tts_request(client, sample["text"], temp_path, semaphore)
            try:
                os.remove(temp_path)
            except Exception:
                pass
    
    console.print("[green]Warmup complete[/green]")


async def run_benchmark(config: BenchmarkConfig) -> BenchmarkMetrics:
    """Run the benchmark.
    
    Args:
        config: Benchmark configuration
        
    Returns:
        Computed metrics
    """
    console.print(f"\n[bold blue]Waveperf Benchmark[/bold blue]")
    console.print(f"Service: {config.service.value.upper()}")
    console.print(f"Client: {config.client.value}")
    console.print(f"Model: {config.model}")
    console.print(f"Concurrency: {config.concurrency}")
    console.print(f"Requests: {config.num_requests}")
    console.print()
    
    # Load samples
    if config.service == ServiceType.STT:
        if not config.dataset:
            raise ValueError("Dataset is required for STT benchmarking")
        
        console.print(f"[yellow]Loading dataset: {config.dataset}[/yellow]")
        samples = load_dataset_samples(
            config.dataset,
            config.num_requests,
            seed=42,
        )
        console.print(f"[green]Loaded {len(samples)} audio samples[/green]")
    else:
        # TTS - generate or load text samples
        if config.dataset:
            # Load text from dataset or file
            dataset_path = Path(config.dataset)
            if dataset_path.exists() and dataset_path.is_file():
                with open(dataset_path) as f:
                    texts = [line.strip() for line in f if line.strip()]
                samples = [{"text": t, "index": i} for i, t in enumerate(texts[:config.num_requests])]
            else:
                # Try HuggingFace dataset for texts
                samples = generate_tts_samples(config.num_requests)
        else:
            samples = generate_tts_samples(config.num_requests)
        console.print(f"[green]Prepared {len(samples)} text samples[/green]")
    
    # Extend samples if needed
    if len(samples) < config.num_requests:
        multiplier = (config.num_requests // len(samples)) + 1
        samples = (samples * multiplier)[:config.num_requests]
    
    # Initialize client
    async with get_client(config) as client:
        # Run warmup
        await run_warmup(client, config, samples)
        
        # Prepare for benchmark
        semaphore = asyncio.Semaphore(config.concurrency)
        results: list[RequestResult] = []
        
        # Create temp directory for TTS outputs
        tts_output_dir = None
        if config.service == ServiceType.TTS:
            tts_output_dir = tempfile.mkdtemp(prefix="waveperf_tts_")
        
        # Run benchmark
        console.print(f"\n[bold]Starting benchmark...[/bold]")
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("Processing requests", total=config.num_requests)
            
            start_time = time.perf_counter()
            
            if config.service == ServiceType.STT:
                # Create tasks for all STT requests
                tasks = []
                for i, sample in enumerate(samples[:config.num_requests]):
                    tasks.append(run_stt_request(client, sample["audio_path"], semaphore))
                
                # Process with progress updates
                for coro in asyncio.as_completed(tasks):
                    result = await coro
                    results.append(result)
                    progress.update(task, advance=1)
            else:
                # Create tasks for all TTS requests
                tasks = []
                for i, sample in enumerate(samples[:config.num_requests]):
                    output_path = os.path.join(tts_output_dir, f"output_{i}.mp3")
                    tasks.append(run_tts_request(client, sample["text"], output_path, semaphore))
                
                # Process with progress updates
                for coro in asyncio.as_completed(tasks):
                    result = await coro
                    results.append(result)
                    progress.update(task, advance=1)
            
            end_time = time.perf_counter()
            total_time = end_time - start_time
    
    # Compute metrics
    metrics = compute_metrics(results, total_time)
    
    return metrics


def print_metrics(metrics: BenchmarkMetrics) -> None:
    """Print metrics in a formatted table.
    
    Args:
        metrics: Benchmark metrics to display
    """
    console.print()
    
    # Summary table
    table = Table(title="Benchmark Results", show_header=True, header_style="bold magenta")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right", style="green")
    
    table.add_row("Total Requests", str(metrics.total_requests))
    table.add_row("Passed Requests", str(metrics.passed_requests))
    table.add_row("Failed Requests", str(metrics.failed_requests))
    table.add_row("─" * 20, "─" * 15)
    table.add_row("Total Audio Duration", f"{metrics.total_audio_duration:.2f} s")
    table.add_row("Total Time", f"{metrics.total_time:.2f} s")
    table.add_row("─" * 20, "─" * 15)
    table.add_row("RTF (Real-Time Factor)", f"{metrics.rtf:.4f}")
    table.add_row("Throughput", f"{metrics.throughput:.2f} req/s")
    table.add_row("─" * 20, "─" * 15)
    table.add_row("Avg Latency", f"{metrics.avg_latency * 1000:.2f} ms")
    table.add_row("P50 Latency", f"{metrics.p50_latency * 1000:.2f} ms")
    table.add_row("P90 Latency", f"{metrics.p90_latency * 1000:.2f} ms")
    table.add_row("P99 Latency", f"{metrics.p99_latency * 1000:.2f} ms")
    table.add_row("Min Latency", f"{metrics.min_latency * 1000:.2f} ms")
    table.add_row("Max Latency", f"{metrics.max_latency * 1000:.2f} ms")
    
    console.print(table)


def save_metrics(metrics: BenchmarkMetrics, output_path: str) -> None:
    """Save metrics to a JSON file.
    
    Args:
        metrics: Benchmark metrics
        output_path: Path to save JSON
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w") as f:
        json.dump(metrics.to_dict(), f, indent=2)
    
    console.print(f"\n[green]Results saved to: {output_path}[/green]")
