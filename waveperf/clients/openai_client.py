"""OpenAI-compatible client for STT/TTS services."""

import os
import time
from pathlib import Path
from typing import Any

import httpx
import soundfile as sf

from waveperf.clients.base import BaseClient
from waveperf.models import RequestResult


class OpenAIClient(BaseClient):
    """OpenAI-compatible client for STT and TTS APIs."""

    def __init__(
        self,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float = 120.0,
        **kwargs: Any,
    ):
        """Initialize OpenAI client.
        
        Args:
            model: Model name (e.g., whisper-1, tts-1)
            base_url: Base URL for the API (defaults to OpenAI)
            api_key: API key (defaults to OPENAI_API_KEY env var)
            timeout: Request timeout in seconds
            **kwargs: Additional parameters
        """
        super().__init__(model, base_url, api_key, **kwargs)
        
        self.base_url = base_url or "https://api.openai.com/v1"
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.timeout = timeout
        
        # TTS specific params
        self.voice = kwargs.get("voice", "alloy")
        self.response_format = kwargs.get("response_format", "mp3")
        self.speed = kwargs.get("speed", 1.0)
        
        # STT specific params
        self.language = kwargs.get("language")
        
        self._client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create HTTP client."""
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                },
                timeout=httpx.Timeout(self.timeout),
            )
        return self._client

    async def transcribe(self, audio_path: str) -> RequestResult:
        """Transcribe audio using OpenAI Whisper API.
        
        Args:
            audio_path: Path to the audio file
            
        Returns:
            RequestResult with transcription
        """
        client = await self._get_client()
        
        try:
            # Get audio duration
            audio_info = sf.info(audio_path)
            audio_duration = audio_info.duration
            
            start_time = time.perf_counter()
            
            with open(audio_path, "rb") as audio_file:
                files = {
                    "file": (Path(audio_path).name, audio_file, "audio/mpeg"),
                }
                data = {
                    "model": self.model,
                }
                if self.language:
                    data["language"] = self.language
                
                response = await client.post(
                    "/audio/transcriptions",
                    files=files,
                    data=data,
                )
            
            end_time = time.perf_counter()
            latency = end_time - start_time
            
            if response.status_code == 200:
                result = response.json()
                transcription = result.get("text", "")
                return RequestResult(
                    success=True,
                    latency=latency,
                    audio_duration=audio_duration,
                    output=transcription,
                )
            else:
                return RequestResult(
                    success=False,
                    latency=latency,
                    audio_duration=audio_duration,
                    error=f"HTTP {response.status_code}: {response.text}",
                )
                
        except Exception as e:
            return RequestResult(
                success=False,
                latency=0.0,
                audio_duration=0.0,
                error=str(e),
            )

    async def synthesize(self, text: str, output_path: str) -> RequestResult:
        """Synthesize text to audio using OpenAI TTS API.
        
        Args:
            text: Text to synthesize
            output_path: Path to save the audio file
            
        Returns:
            RequestResult with audio info
        """
        client = await self._get_client()
        
        try:
            start_time = time.perf_counter()
            
            response = await client.post(
                "/audio/speech",
                json={
                    "model": self.model,
                    "input": text,
                    "voice": self.voice,
                    "response_format": self.response_format,
                    "speed": self.speed,
                },
            )
            
            end_time = time.perf_counter()
            latency = end_time - start_time
            
            if response.status_code == 200:
                # Save audio to file
                Path(output_path).parent.mkdir(parents=True, exist_ok=True)
                with open(output_path, "wb") as f:
                    f.write(response.content)
                
                # Get audio duration
                try:
                    audio_info = sf.info(output_path)
                    audio_duration = audio_info.duration
                except Exception:
                    # Estimate duration for formats sf can't read
                    # Rough estimate: 150 words per minute, ~5 chars per word
                    audio_duration = len(text) / 5 / 150 * 60
                
                return RequestResult(
                    success=True,
                    latency=latency,
                    audio_duration=audio_duration,
                    output=output_path,
                )
            else:
                return RequestResult(
                    success=False,
                    latency=latency,
                    audio_duration=0.0,
                    error=f"HTTP {response.status_code}: {response.text}",
                )
                
        except Exception as e:
            return RequestResult(
                success=False,
                latency=0.0,
                audio_duration=0.0,
                error=str(e),
            )

    async def close(self) -> None:
        """Close the HTTP client."""
        if self._client:
            await self._client.aclose()
            self._client = None
