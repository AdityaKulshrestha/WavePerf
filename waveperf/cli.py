"""CLI entry point for Waveperf."""

import asyncio
import os
import sys

import click

from waveperf.benchmark import print_metrics, run_benchmark, save_metrics
from waveperf.models import BenchmarkConfig, ClientType, ServiceType


@click.group()
@click.version_option(package_name="waveperf")
def main():
    """Waveperf - Benchmark toolkit for STT and TTS services."""
    pass


@main.command()
@click.option(
    "--client",
    type=click.Choice(["openai"]),
    default="openai",
    help="Client to use for API calls",
)
@click.option(
    "--service",
    type=click.Choice(["stt", "tts"]),
    required=True,
    help="Service type to benchmark",
)
@click.option(
    "--model",
    type=str,
    required=True,
    help="Model name (e.g., whisper-1, tts-1)",
)
@click.option(
    "--concurrency",
    type=int,
    default=1,
    help="Number of concurrent requests",
)
@click.option(
    "--dataset",
    type=str,
    default=None,
    help="Dataset path (local dir, file, or HuggingFace dataset)",
)
@click.option(
    "--num-requests",
    type=int,
    default=100,
    help="Total number of requests to make",
)
@click.option(
    "--save-output",
    type=str,
    default=None,
    help="Path to save results JSON (prints to terminal if not specified)",
)
@click.option(
    "--warmup-runs",
    type=int,
    default=3,
    help="Number of warmup requests before benchmarking",
)
@click.option(
    "--base-url",
    type=str,
    default=None,
    help="Base URL for API (overrides default)",
)
@click.option(
    "--api-key",
    type=str,
    default=None,
    help="API key (defaults to OPENAI_API_KEY env var)",
)
@click.option(
    "--voice",
    type=str,
    default="alloy",
    help="Voice for TTS (default: alloy)",
)
@click.option(
    "--language",
    type=str,
    default=None,
    help="Language code for STT (e.g., en, hi)",
)
def bench(
    client: str,
    service: str,
    model: str,
    concurrency: int,
    dataset: str | None,
    num_requests: int,
    save_output: str | None,
    warmup_runs: int,
    base_url: str | None,
    api_key: str | None,
    voice: str,
    language: str | None,
):
    """Run benchmark against STT/TTS service.
    
    Examples:
    
        # Benchmark OpenAI Whisper STT
        waveperf bench --service stt --model whisper-1 --dataset ./audio_files/ --num-requests 50
        
        # Benchmark OpenAI TTS with concurrency
        waveperf bench --service tts --model tts-1 --concurrency 4 --num-requests 100
        
        # Benchmark with HuggingFace dataset
        waveperf bench --service stt --model whisper-1 --dataset mozilla-foundation/common_voice_11_0:en:test
        
        # Save results to file
        waveperf bench --service stt --model whisper-1 --dataset ./audio/ --save-output results.json
    """
    # Validate inputs
    if service == "stt" and not dataset:
        click.echo("Error: --dataset is required for STT benchmarking", err=True)
        sys.exit(1)
    
    # Build config
    config = BenchmarkConfig(
        client=ClientType(client),
        service=ServiceType(service),
        model=model,
        concurrency=concurrency,
        num_requests=num_requests,
        warmup_runs=warmup_runs,
        dataset=dataset,
        base_url=base_url,
        api_key=api_key,
        extra_params={
            "voice": voice,
            "language": language,
        },
    )
    
    # Run benchmark
    try:
        metrics = asyncio.run(run_benchmark(config))
        
        # Output results
        print_metrics(metrics)
        
        if save_output:
            save_metrics(metrics, save_output)
            
    except KeyboardInterrupt:
        click.echo("\nBenchmark interrupted by user", err=True)
        sys.exit(1)
    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)


@main.command()
def info():
    """Show information about Waveperf."""
    from waveperf import __version__
    
    click.echo(f"Waveperf v{__version__}")
    click.echo()
    click.echo("Supported clients:")
    click.echo("  - openai (OpenAI-compatible APIs)")
    click.echo()
    click.echo("Supported services:")
    click.echo("  - stt (Speech-to-Text)")
    click.echo("  - tts (Text-to-Speech)")
    click.echo()
    click.echo("Environment variables:")
    click.echo(f"  OPENAI_API_KEY: {'set' if os.getenv('OPENAI_API_KEY') else 'not set'}")


if __name__ == "__main__":
    main()
