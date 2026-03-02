"""Metrics computation for Waveperf."""

import numpy as np

from waveperf.models import BenchmarkMetrics, RequestResult


def compute_metrics(
    results: list[RequestResult],
    total_time: float,
) -> BenchmarkMetrics:
    """Compute benchmark metrics from results.
    
    Args:
        results: List of request results
        total_time: Total benchmark duration in seconds
        
    Returns:
        Computed benchmark metrics
    """
    total_requests = len(results)
    passed_results = [r for r in results if r.success]
    failed_results = [r for r in results if not r.success]
    
    passed_requests = len(passed_results)
    failed_requests = len(failed_results)
    
    # Calculate audio duration
    total_audio_duration = sum(r.audio_duration for r in passed_results)
    
    # Calculate latencies for successful requests
    latencies = [r.latency for r in passed_results]
    
    if latencies:
        latencies_arr = np.array(latencies)
        avg_latency = float(np.mean(latencies_arr))
        p50_latency = float(np.percentile(latencies_arr, 50))
        p90_latency = float(np.percentile(latencies_arr, 90))
        p99_latency = float(np.percentile(latencies_arr, 99))
        min_latency = float(np.min(latencies_arr))
        max_latency = float(np.max(latencies_arr))
    else:
        avg_latency = 0.0
        p50_latency = 0.0
        p90_latency = 0.0
        p99_latency = 0.0
        min_latency = 0.0
        max_latency = 0.0
    
    # Calculate RTF (Real-Time Factor)
    # RTF < 1 means faster than real-time
    if total_audio_duration > 0:
        rtf = total_time / total_audio_duration
    else:
        rtf = 0.0
    
    # Calculate throughput (requests per second)
    if total_time > 0:
        throughput = passed_requests / total_time
    else:
        throughput = 0.0
    
    return BenchmarkMetrics(
        total_requests=total_requests,
        passed_requests=passed_requests,
        failed_requests=failed_requests,
        total_audio_duration=total_audio_duration,
        total_time=total_time,
        rtf=rtf,
        throughput=throughput,
        avg_latency=avg_latency,
        p50_latency=p50_latency,
        p90_latency=p90_latency,
        p99_latency=p99_latency,
        min_latency=min_latency,
        max_latency=max_latency,
    )
