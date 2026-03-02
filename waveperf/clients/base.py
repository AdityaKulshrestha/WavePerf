"""Base client interface for STT/TTS services."""

from abc import ABC, abstractmethod
from typing import Any

from waveperf.models import RequestResult


class BaseClient(ABC):
    """Abstract base class for STT/TTS service clients."""

    def __init__(
        self,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None,
        **kwargs: Any,
    ):
        """Initialize the client.
        
        Args:
            model: Model name/identifier to use
            base_url: Base URL for the API (optional)
            api_key: API key for authentication (optional)
            **kwargs: Additional client-specific parameters
        """
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self.extra_params = kwargs

    @abstractmethod
    async def transcribe(self, audio_path: str) -> RequestResult:
        """Transcribe audio to text (STT).
        
        Args:
            audio_path: Path to the audio file
            
        Returns:
            RequestResult with transcription and timing info
        """
        pass

    @abstractmethod
    async def synthesize(self, text: str, output_path: str) -> RequestResult:
        """Synthesize text to audio (TTS).
        
        Args:
            text: Text to synthesize
            output_path: Path to save the generated audio
            
        Returns:
            RequestResult with audio path and timing info
        """
        pass

    async def close(self) -> None:
        """Close any open connections. Override if needed."""
        pass

    async def __aenter__(self):
        """Async context manager entry."""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.close()
