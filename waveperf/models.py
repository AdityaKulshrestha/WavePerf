"""Data models for Waveperf."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ServiceType(str, Enum):
    """Service type enumeration."""
    STT = "stt"
    TTS = "tts"


class ClientType(str, Enum):
    """Client type enumeration."""
    OPENAI = "openai"


@dataclass
class RequestResult:
    """Result of a single request."""
    success: bool
    latency: float  # in seconds
    audio_duration: float  # in seconds
    error: str | None = None
    output: str | None = None  # transcription for STT, audio path for TTS


@dataclass
class BenchmarkConfig:
    """Configuration for benchmark run."""
    client: ClientType
    service: ServiceType
    model: str
    concurrency: int
    num_requests: int
    warmup_runs: int = 3
    dataset: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    extra_params: dict[str, Any] = field(default_factory=dict)


@dataclass
class BenchmarkMetrics:
    """Computed benchmark metrics."""
    total_requests: int
    passed_requests: int
    failed_requests: int
    total_audio_duration: float  # in seconds
    total_time: float  # in seconds
    rtf: float  # Real-Time Factor
    throughput: float  # requests per second
    avg_latency: float  # average latency in seconds
    p50_latency: float  # 50th percentile latency
    p90_latency: float  # 90th percentile latency
    p99_latency: float  # 99th percentile latency
    min_latency: float
    max_latency: float

    def to_dict(self) -> dict[str, Any]:
        """Convert metrics to dictionary."""
        return {
            "total_requests": self.total_requests,
            "passed_requests": self.passed_requests,
            "failed_requests": self.failed_requests,
            "total_audio_duration_s": round(self.total_audio_duration, 3),
            "total_time_s": round(self.total_time, 3),
            "rtf": round(self.rtf, 4),
            "throughput_rps": round(self.throughput, 3),
            "avg_latency_ms": round(self.avg_latency * 1000, 2),
            "p50_latency_ms": round(self.p50_latency * 1000, 2),
            "p90_latency_ms": round(self.p90_latency * 1000, 2),
            "p99_latency_ms": round(self.p99_latency * 1000, 2),
            "min_latency_ms": round(self.min_latency * 1000, 2),
            "max_latency_ms": round(self.max_latency * 1000, 2),
        }
