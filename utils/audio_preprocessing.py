#!/usr/bin/env python3
"""
Audio preprocessing utilities for keyword detection.
Handles MFCC extraction, audio normalization, and data augmentation.
"""

import librosa
import numpy as np
import soundfile as sf
from pathlib import Path
import torch
from typing import Tuple, Optional

class AudioPreprocessor:
    def __init__(self, 
                 sample_rate=16000,
                 n_mfcc=13,
                 n_fft=512,
                 hop_length=256,
                 duration=2.0):
        """
        Initialize audio preprocessor.
        
        Args:
            sample_rate: Audio sample rate
            n_mfcc: Number of MFCC coefficients
            n_fft: FFT window size
            hop_length: Number of samples between frames
            duration: Expected duration of audio clips in seconds
        """
        self.sample_rate = sample_rate
        self.n_mfcc = n_mfcc
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.duration = duration
        self.target_length = int(sample_rate * duration)
        
        # Calculate expected MFCC shape
        self.mfcc_frames = 1 + (self.target_length - self.n_fft) // self.hop_length
    
    def load_audio(self, file_path: Path) -> np.ndarray:
        """Load audio file and resample if necessary."""
        audio, sr = librosa.load(file_path, sr=self.sample_rate)
        return audio
    
    def normalize_length(self, audio: np.ndarray) -> np.ndarray:
        """Normalize audio to target length by padding or truncating."""
        if len(audio) > self.target_length:
            # Truncate
            start = (len(audio) - self.target_length) // 2
            audio = audio[start:start + self.target_length]
        elif len(audio) < self.target_length:
            # Pad with zeros
            padding = self.target_length - len(audio)
            pad_before = padding // 2
            pad_after = padding - pad_before
            audio = np.pad(audio, (pad_before, pad_after), mode='constant')
        
        return audio
    
    def extract_mfcc(self, audio: np.ndarray) -> np.ndarray:
        """Extract MFCC features from audio."""
        # Ensure audio is the right length
        audio = self.normalize_length(audio)
        
        # Extract MFCCs
        mfccs = librosa.feature.mfcc(
            y=audio,
            sr=self.sample_rate,
            n_mfcc=self.n_mfcc,
            n_fft=self.n_fft,
            hop_length=self.hop_length
        )
        
        # Normalize MFCCs
        mfccs = (mfccs - np.mean(mfccs, axis=1, keepdims=True)) / (np.std(mfccs, axis=1, keepdims=True) + 1e-8)
        
        return mfccs
    
    def augment_audio(self, audio: np.ndarray, augment_type: str = 'noise') -> np.ndarray:
        """Apply advanced data augmentation to audio."""
        if augment_type == 'noise':
            # Add random noise with variable intensity
            noise_factor = np.random.uniform(0.001, 0.01)
            noise = np.random.normal(0, noise_factor, audio.shape)
            return audio + noise
        
        elif augment_type == 'pitch_shift':
            # Pitch shift with more variation
            shift_steps = np.random.uniform(-3, 3)
            return librosa.effects.pitch_shift(audio, sr=self.sample_rate, n_steps=shift_steps)
        
        elif augment_type == 'time_stretch':
            # Time stretching with wider range
            rate = np.random.uniform(0.85, 1.15)
            stretched = librosa.effects.time_stretch(audio, rate=rate)
            return self.normalize_length(stretched)
        
        elif augment_type == 'volume':
            # Volume adjustment with more variation
            factor = np.random.uniform(0.5, 1.5)
            return audio * factor
        
        elif augment_type == 'spec_noise':
            # Add spectral noise
            spec = librosa.stft(audio)
            noise_spec = np.random.normal(0, 0.01, spec.shape) + 1j * np.random.normal(0, 0.01, spec.shape)
            augmented_spec = spec + noise_spec * np.abs(spec) * 0.1
            return librosa.istft(augmented_spec)
        
        elif augment_type == 'freq_mask':
            # Frequency masking in STFT domain
            spec = librosa.stft(audio)
            freq_mask_size = np.random.randint(1, min(10, spec.shape[0] // 4))
            freq_start = np.random.randint(0, spec.shape[0] - freq_mask_size)
            spec[freq_start:freq_start + freq_mask_size, :] *= 0.1
            return librosa.istft(spec)
        
        elif augment_type == 'time_mask':
            # Time masking
            mask_size = np.random.randint(1, min(int(0.1 * len(audio)), len(audio) // 10))
            start = np.random.randint(0, len(audio) - mask_size)
            masked_audio = audio.copy()
            masked_audio[start:start + mask_size] *= 0.1
            return masked_audio
        
        elif augment_type == 'reverb':
            # Simple reverb effect
            delay = np.random.randint(int(0.01 * self.sample_rate), int(0.05 * self.sample_rate))
            decay = np.random.uniform(0.1, 0.3)
            reverb_audio = audio.copy()
            if delay < len(audio):
                reverb_audio[delay:] += audio[:-delay] * decay
            return reverb_audio
        
        elif augment_type == 'formant_shift':
            # Formant shifting (simplified)
            spec = librosa.stft(audio)
            freq_shift = np.random.uniform(0.9, 1.1)
            # Apply frequency scaling
            shifted_spec = np.zeros_like(spec)
            for i in range(spec.shape[1]):
                freq_indices = np.arange(spec.shape[0]) * freq_shift
                freq_indices = np.clip(freq_indices, 0, spec.shape[0] - 1).astype(int)
                shifted_spec[:, i] = spec[freq_indices, i]
            return librosa.istft(shifted_spec)
        
        return audio
    
    def process_file(self, file_path: Path, augment: bool = False) -> np.ndarray:
        """Process a single audio file to MFCC features."""
        audio = self.load_audio(file_path)
        
        if augment:
            # Randomly choose from expanded augmentation types
            aug_types = ['noise', 'volume', 'spec_noise', 'time_mask', 'freq_mask', 'reverb']
            aug_type = np.random.choice(aug_types)
            audio = self.augment_audio(audio, aug_type)
        
        mfccs = self.extract_mfcc(audio)
        return mfccs
    
    def process_batch(self, file_paths: list, labels: list, augment: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        """Process a batch of audio files."""
        features = []
        processed_labels = []
        
        for file_path, label in zip(file_paths, labels):
            try:
                mfcc = self.process_file(Path(file_path), augment=augment)
                features.append(mfcc)
                processed_labels.append(label)
                
                # If augmenting, create additional samples with varied techniques
                if augment and np.random.random() < 0.7:  # Increased probability
                    audio = self.load_audio(Path(file_path))
                    # Apply multiple augmentations
                    aug_types = ['noise', 'volume', 'time_mask', 'freq_mask']
                    for _ in range(np.random.randint(1, 3)):  # 1-2 additional samples
                        aug_type = np.random.choice(aug_types)
                        aug_audio = self.augment_audio(audio, aug_type)
                        aug_mfcc = self.extract_mfcc(aug_audio)
                        features.append(aug_mfcc)
                        processed_labels.append(label)
                    
            except Exception as e:
                print(f"Error processing {file_path}: {e}")
                continue
        
        if not features:
            raise ValueError("No valid audio files processed")
        
        # Convert to tensors
        features = np.stack(features)
        features = torch.FloatTensor(features)
        labels = torch.LongTensor(processed_labels)
        
        return features, labels

def create_dataset(data_dir: Path, test_split: float = 0.2, augment: bool = True) -> dict:
    """Create train/test datasets from audio files."""
    preprocessor = AudioPreprocessor()
    
    # Collect file paths and labels
    aipoc_files = list((data_dir / "aipoc").glob("*.wav"))
    other_files = list((data_dir / "other").glob("*.wav"))
    
    print(f"Found {len(aipoc_files)} 'aipoc' samples")
    print(f"Found {len(other_files)} 'other' samples")
    
    # Create balanced dataset
    min_samples = min(len(aipoc_files), len(other_files))
    aipoc_files = aipoc_files[:min_samples]
    other_files = other_files[:min_samples]
    
    # Combine files and labels
    all_files = aipoc_files + other_files
    all_labels = [1] * len(aipoc_files) + [0] * len(other_files)
    
    # Shuffle data
    indices = np.random.permutation(len(all_files))
    all_files = [all_files[i] for i in indices]
    all_labels = [all_labels[i] for i in indices]
    
    # Split into train/test
    split_idx = int(len(all_files) * (1 - test_split))
    
    train_files = all_files[:split_idx]
    train_labels = all_labels[:split_idx]
    test_files = all_files[split_idx:]
    test_labels = all_labels[split_idx:]
    
    print(f"Train samples: {len(train_files)} (aipoc: {sum(train_labels)}, other: {len(train_labels) - sum(train_labels)})")
    print(f"Test samples: {len(test_files)} (aipoc: {sum(test_labels)}, other: {len(test_labels) - sum(test_labels)})")
    
    # Process datasets
    print("Processing training data...")
    train_features, train_labels_tensor = preprocessor.process_batch(train_files, train_labels, augment=augment)
    
    print("Processing test data...")
    test_features, test_labels_tensor = preprocessor.process_batch(test_files, test_labels, augment=False)
    
    return {
        'train_features': train_features,
        'train_labels': train_labels_tensor,
        'test_features': test_features,
        'test_labels': test_labels_tensor,
        'preprocessor': preprocessor
    }