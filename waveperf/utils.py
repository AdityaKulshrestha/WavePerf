"""Utility functions for Waveperf."""

import os
import random
import tempfile
from pathlib import Path
from typing import Any

import soundfile as sf


def get_audio_files_from_directory(directory: str, extensions: tuple = (".wav", ".mp3", ".flac", ".ogg", ".m4a")) -> list[str]:
    """Get all audio files from a directory.
    
    Args:
        directory: Path to directory containing audio files
        extensions: Tuple of valid audio extensions
        
    Returns:
        List of audio file paths
    """
    audio_files = []
    dir_path = Path(directory)
    
    if not dir_path.exists():
        raise ValueError(f"Directory does not exist: {directory}")
    
    for ext in extensions:
        audio_files.extend(str(p) for p in dir_path.rglob(f"*{ext}"))
    
    return sorted(audio_files)


def load_dataset_samples(
    dataset_path: str,
    num_samples: int,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Load samples from a dataset.
    
    Supports:
    - Local directory with audio files
    - HuggingFace dataset name
    
    Args:
        dataset_path: Path to local dir or HuggingFace dataset name
        num_samples: Number of samples to load
        seed: Random seed for sampling
        
    Returns:
        List of sample dicts with 'audio_path' and optionally 'text' keys
    """
    random.seed(seed)
    
    # Check if it's a local directory
    if os.path.isdir(dataset_path):
        audio_files = get_audio_files_from_directory(dataset_path)
        if not audio_files:
            raise ValueError(f"No audio files found in {dataset_path}")
        
        # Sample files
        if len(audio_files) > num_samples:
            audio_files = random.sample(audio_files, num_samples)
        
        return [{"audio_path": path} for path in audio_files]
    
    # Try loading as HuggingFace dataset
    try:
        from datasets import load_dataset
        
        # Parse dataset name (format: name or name:config:split)
        parts = dataset_path.split(":")
        ds_name = parts[0]
        ds_config = parts[1] if len(parts) > 1 else None
        ds_split = parts[2] if len(parts) > 2 else "test"
        
        if ds_config:
            dataset = load_dataset(ds_name, ds_config, split=ds_split, trust_remote_code=True)
        else:
            dataset = load_dataset(ds_name, split=ds_split, trust_remote_code=True)
        
        # Sample from dataset
        actual_samples = min(num_samples, len(dataset))
        indices = random.sample(range(len(dataset)), actual_samples)
        
        samples = []
        temp_dir = tempfile.mkdtemp(prefix="waveperf_")
        
        for idx in indices:
            item = dataset[idx]
            
            # Extract audio
            if "audio" in item:
                audio_data = item["audio"]
                audio_array = audio_data["array"]
                sampling_rate = audio_data["sampling_rate"]
            elif "speech" in item:
                audio_array = item["speech"]
                sampling_rate = item.get("sampling_rate", 16000)
            else:
                continue
            
            # Save to temp file
            audio_path = os.path.join(temp_dir, f"sample_{idx}.wav")
            sf.write(audio_path, audio_array, sampling_rate)
            
            # Get reference text if available
            text = None
            for key in ["text", "sentence", "transcription"]:
                if key in item:
                    text = item[key]
                    break
            
            samples.append({
                "audio_path": audio_path,
                "text": text,
            })
        
        return samples
        
    except Exception as e:
        raise ValueError(f"Failed to load dataset '{dataset_path}': {e}")


def generate_tts_samples(num_samples: int, seed: int = 42) -> list[dict[str, str]]:
    """Generate sample texts for TTS benchmarking.
    
    Args:
        num_samples: Number of samples to generate
        seed: Random seed
        
    Returns:
        List of dicts with 'text' key
    """
    random.seed(seed)
    
    # Sample texts of varying lengths
    sample_texts = [
        "Hello, how are you today?",
        "The quick brown fox jumps over the lazy dog.",
        "Welcome to our speech synthesis benchmark test.",
        "Artificial intelligence is transforming the way we interact with technology.",
        "The weather forecast predicts sunny skies with a high of seventy-five degrees.",
        "Please remember to submit your reports by the end of the business day.",
        "Machine learning models require large amounts of training data to perform well.",
        "The new software update includes several bug fixes and performance improvements.",
        "Natural language processing enables computers to understand human speech.",
        "Cloud computing provides scalable resources for running complex applications.",
        "The research team discovered a breakthrough in quantum computing algorithms.",
        "Virtual assistants are becoming increasingly integrated into our daily lives.",
        "Deep learning neural networks can recognize patterns in complex datasets.",
        "The conference will feature presentations from leading experts in the field.",
        "Renewable energy sources are essential for sustainable development.",
        "The museum exhibits artifacts from ancient civilizations around the world.",
        "Real-time translation services break down language barriers in global communication.",
        "Autonomous vehicles use sensors and AI to navigate roads safely.",
        "The symphony orchestra performed a magnificent rendition of the classical masterpiece.",
        "Biotechnology advances are revolutionizing healthcare and medicine.",
    ]
    
    samples = []
    for i in range(num_samples):
        text = sample_texts[i % len(sample_texts)]
        samples.append({"text": text, "index": i})
    
    return samples


def get_audio_duration(audio_path: str) -> float:
    """Get duration of an audio file in seconds.
    
    Args:
        audio_path: Path to audio file
        
    Returns:
        Duration in seconds
    """
    try:
        info = sf.info(audio_path)
        return info.duration
    except Exception:
        return 0.0
