#!/usr/bin/env python3
"""
Data collection script for keyword detection training.
Records audio samples for the keyword "aipoc" and background/other sounds.
"""

import os
import sounddevice as sd
import soundfile as sf
import numpy as np
import time
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from utils.logger import get_logger

class DataCollector:
    def __init__(self, sample_rate=16000, duration=2.0):
        self.sample_rate = sample_rate
        self.duration = duration
        self.data_dir = Path(__file__).parent.parent / "data"
        
        # Initialize logging
        self.logger = get_logger()
        self.logger.app_logger.info(f"Data collection initialized - Sample rate: {sample_rate}Hz, Duration: {duration}s")
        
        # Create directories
        (self.data_dir / "raw").mkdir(exist_ok=True)
        (self.data_dir / "aipoc").mkdir(exist_ok=True)
        (self.data_dir / "other").mkdir(exist_ok=True)
    
    def record_sample(self):
        """Record a single audio sample."""
        print(f"Recording for {self.duration} seconds...")
        audio = sd.rec(
            int(self.duration * self.sample_rate), 
            samplerate=self.sample_rate, 
            channels=1, 
            dtype=np.float32
        )
        sd.wait()
        return audio.flatten()
    
    def collect_keyword_samples(self, num_samples=100):
        """Collect positive samples of the keyword 'aipoc'."""
        print(f"\n=== COLLECTING KEYWORD SAMPLES ===")
        print(f"You will record {num_samples} samples of saying 'aipoc'")
        print("Press Enter when ready to start each recording...")
        
        for i in range(num_samples):
            input(f"\nSample {i+1}/{num_samples} - Press Enter and say 'aipoc': ")
            
            # Countdown
            for count in [1]:
                print(f"{count}...")
                time.sleep(1)
            print("Recording NOW!")
            
            audio = self.record_sample()
            
            # Save the sample
            filename = self.data_dir / "aipoc" / f"aipoc_{i+1:03d}.wav"
            sf.write(filename, audio, self.sample_rate)
            print(f"Saved: {filename}")
            
            # Log data collection
            self.logger.log_data_collection("aipoc", i+1, filename)
    
    def collect_background_samples(self, num_samples=100):
        """Collect negative samples (background noise, other words)."""
        print(f"\n=== COLLECTING BACKGROUND SAMPLES ===")
        print(f"You will record {num_samples} samples of:")
        print("- Background noise")
        print("- Other words (not 'aipoc')")
        print("- Random sounds")
        print("Press Enter when ready to start each recording...")
        
        for i in range(num_samples):
            input(f"\nSample {i+1}/{num_samples} - Press Enter for background/other: ")
            
            # Countdown
            for count in [3, 2, 1]:
                print(f"{count}...")
                time.sleep(1)
            print("Recording NOW!")
            
            audio = self.record_sample()
            
            # Save the sample
            filename = self.data_dir / "other" / f"other_{i+1:03d}.wav"
            sf.write(filename, audio, self.sample_rate)
            print(f"Saved: {filename}")
            
            # Log data collection
            self.logger.log_data_collection("other", i+1, filename)
    
    def test_microphone(self):
        """Test microphone setup."""
        print("=== MICROPHONE TEST ===")
        print("Available audio devices:")
        print(sd.query_devices())
        
        input("\nPress Enter to test recording...")
        audio = self.record_sample()
        
        test_file = self.data_dir / "raw" / "test_recording.wav"
        sf.write(test_file, audio, self.sample_rate)
        print(f"Test recording saved to: {test_file}")
        print("Play it back to verify audio quality!")
        
        # Log microphone test
        self.logger.app_logger.info(f"Microphone test completed - File: {test_file}")
        
        # Analyze audio quality
        audio_level = np.sqrt(np.mean(audio**2))
        max_amplitude = np.max(np.abs(audio))
        self.logger.app_logger.info(f"Audio quality - RMS: {audio_level:.4f}, Max: {max_amplitude:.4f}")
        
        if audio_level < 0.01:
            self.logger.app_logger.warning("Low audio level detected - check microphone volume")
        if max_amplitude > 0.95:
            self.logger.app_logger.warning("Audio clipping detected - reduce microphone gain")

def main():
    collector = DataCollector()
    
    while True:
        print("\n" + "="*50)
        print("KEYWORD DETECTION DATA COLLECTOR")
        print("="*50)
        print("1. Test microphone")
        print("2. Collect keyword samples ('aipoc')")
        print("3. Collect background/other samples")
        print("4. Exit")
        
        choice = input("\nSelect option (1-4): ").strip()
        
        if choice == "1":
            collector.test_microphone()
        elif choice == "2":
            num_samples = int(input("Number of 'aipoc' samples to collect (default 100): ") or 100)
            collector.collect_keyword_samples(num_samples)
        elif choice == "3":
            num_samples = int(input("Number of background samples to collect (default 100): ") or 100)
            collector.collect_background_samples(num_samples)
        elif choice == "4":
            print("Goodbye!")
            break
        else:
            print("Invalid choice. Please select 1-4.")

if __name__ == "__main__":
    main()