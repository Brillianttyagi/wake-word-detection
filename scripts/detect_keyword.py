#!/usr/bin/env python3
"""
Real-time keyword detection script for Raspberry Pi.
Listens for the keyword "aipoc" and returns True when detected.
"""

import torch
import sounddevice as sd
import numpy as np
import librosa
import json
import time
import threading
import queue
from pathlib import Path
import sys
from datetime import datetime

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from utils.audio_preprocessing import AudioPreprocessor
from utils.logger import get_logger

class KeywordDetector:
    def __init__(self, model_path, config_path=None, device='cpu'):
        self.device = torch.device(device)
        self.model_path = Path(model_path)
        self.config_path = Path(config_path) if config_path else None
        
        # Default configuration
        self.config = {
            'model_info': {
                'input_shape': [13, 32],
                'output_classes': ['other', 'aipoc'],
                'sample_rate': 16000,
                'audio_duration': 2.0,
                'threshold': 0.8
            },
            'preprocessing': {
                'n_mfcc': 13,
                'n_fft': 512,
                'hop_length': 256,
                'normalize_length': True
            }
        }
        
        # Load configuration if provided
        if self.config_path and self.config_path.exists():
            self.load_config()
        
        # Initialize preprocessor
        self.preprocessor = AudioPreprocessor(
            sample_rate=self.config['model_info']['sample_rate'],
            n_mfcc=self.config['preprocessing']['n_mfcc'],
            n_fft=self.config['preprocessing']['n_fft'],
            hop_length=self.config['preprocessing']['hop_length'],
            duration=self.config['model_info']['audio_duration']
        )
        
        # Load model
        self.model = None
        self.load_model()
        
        # Audio recording setup
        self.sample_rate = self.config['model_info']['sample_rate']
        self.duration = self.config['model_info']['audio_duration']
        self.buffer_size = int(self.sample_rate * self.duration)
        
        # Detection state
        self.is_listening = False
        self.detection_callback = None
        self.audio_queue = queue.Queue()
        self.detection_count = 0
        self.last_detection_time = None
        
        # Duplicate detection prevention
        self.detection_cooldown = self.config['model_info'].get('detection_cooldown', 1.5)  # Configurable cooldown
        self.last_detection_timestamp = None
        
        # Performance monitoring
        self.processing_times = []
        
        # Initialize logging
        self.logger = get_logger()
        
        # Log initialization
        init_config = {
            'model_path': str(model_path),
            'config_path': str(config_path) if config_path else None,
            'device': str(device),
            'threshold': self.config['model_info']['threshold'],
            'sample_rate': self.config['model_info']['sample_rate']
        }
        self.logger.log_detection_start(init_config)
        
    def load_config(self):
        """Load configuration from JSON file."""
        print(f"Loading config from {self.config_path}")
        with open(self.config_path, 'r') as f:
            loaded_config = json.load(f)
            self.config.update(loaded_config)
    
    def load_model(self):
        """Load the trained model."""
        print(f"Loading model from {self.model_path}")
        
        if self.model_path.suffix == '.pt':
            # TorchScript model
            self.model = torch.jit.load(self.model_path, map_location=self.device)
        else:
            # Regular PyTorch model
            checkpoint = torch.load(self.model_path, map_location=self.device)
            # You might need to recreate the model architecture here
            # For simplicity, assuming TorchScript model
            raise ValueError("Please use TorchScript (.pt) model for deployment")
        
        self.model.eval()
        print("Model loaded successfully")
    
    def preprocess_audio(self, audio):
        """Preprocess audio for model inference."""
        try:
            # Extract MFCC features
            mfcc = self.preprocessor.extract_mfcc(audio)
            
            # Convert to tensor and add batch dimension
            mfcc_tensor = torch.FloatTensor(mfcc).unsqueeze(0).to(self.device)
            
            return mfcc_tensor
            
        except Exception as e:
            print(f"Error in preprocessing: {e}")
            return None
    
    def detect_keyword(self, audio):
        """Detect keyword in audio clip."""
        start_time = time.time()
        
        # Preprocess audio
        features = self.preprocess_audio(audio)
        if features is None:
            return False, 0.0
        
        try:
            # Model inference
            with torch.no_grad():
                outputs = self.model(features)
                probabilities = torch.softmax(outputs, dim=1)
                
                # Get probability of keyword class (index 1)
                keyword_prob = probabilities[0, 1].item()
                
                # Binary decision
                is_keyword = keyword_prob > self.config['model_info']['threshold']
                
                # Record processing time
                processing_time = time.time() - start_time
                self.processing_times.append(processing_time)
                
                # Log performance metrics periodically
                if len(self.processing_times) % 20 == 0:
                    import psutil
                    process = psutil.Process()
                    memory_usage = process.memory_info().rss / 1024 / 1024  # MB
                    cpu_usage = psutil.cpu_percent()
                    
                    self.logger.log_performance_metrics(processing_time, memory_usage, cpu_usage)
                
                return is_keyword, keyword_prob
                
        except Exception as e:
            print(f"Error in model inference: {e}")
            return False, 0.0
    
    def audio_callback(self, indata, frames, time, status):
        """Callback function for audio stream."""
        if status:
            print(f"Audio callback status: {status}")
        
        # Add audio data to queue
        audio_data = indata[:, 0]  # Get mono channel
        self.audio_queue.put(audio_data.copy())
    
    def detection_worker(self):
        """Worker thread for processing audio and detecting keywords."""
        audio_buffer = np.array([])
        
        while self.is_listening:
            try:
                # Get audio data from queue
                audio_chunk = self.audio_queue.get(timeout=0.1)
                
                # Add to buffer
                audio_buffer = np.concatenate([audio_buffer, audio_chunk])
                
                # Process when we have enough audio
                if len(audio_buffer) >= self.buffer_size:
                    # Extract the most recent audio segment
                    audio_segment = audio_buffer[-self.buffer_size:]
                    audio_buffer = audio_buffer[-self.buffer_size//4:]  # Keep minimal overlap (25%)
                    
                    # Detect keyword
                    is_keyword, confidence = self.detect_keyword(audio_segment)
                    
                    if is_keyword:
                        # Check for duplicate detection (cooldown period)
                        current_time = time.time()
                        
                        if (self.last_detection_timestamp is None or 
                            current_time - self.last_detection_timestamp >= self.detection_cooldown):
                            
                            self.detection_count += 1
                            self.last_detection_time = datetime.now()
                            self.last_detection_timestamp = current_time
                            
                            print(f"🎯 KEYWORD DETECTED! (confidence: {confidence:.3f})")
                            
                            # Get audio level for logging
                            audio_level = np.sqrt(np.mean(audio_segment**2))
                            processing_time = self.processing_times[-1] if self.processing_times else None
                            
                            # Log detection event
                            self.logger.log_keyword_detection(confidence, audio_level, processing_time)
                            
                            # Call callback if provided
                            if self.detection_callback:
                                self.detection_callback(confidence)
                        else:
                            # Duplicate detection within cooldown period
                            time_since_last = current_time - self.last_detection_timestamp
                            print(f"🔇 Duplicate detection suppressed (cooldown: {time_since_last:.1f}s < {self.detection_cooldown}s)")
                    else:
                        # Check for potential false positive patterns
                        if confidence > 0.3:  # High confidence but below threshold
                            self.logger.log_false_positive(confidence, "high_confidence_below_threshold")
                    
                    # Optional: print periodic status
                    if self.detection_count % 100 == 0 and len(self.processing_times) > 10:
                        avg_time = np.mean(self.processing_times[-100:])
                        print(f"Processed {self.detection_count} windows, avg time: {avg_time*1000:.1f}ms")
                
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Error in detection worker: {e}")
                continue
    
    def start_listening(self, callback=None):
        """Start real-time keyword detection."""
        self.detection_callback = callback
        self.is_listening = True
        
        print(f"Starting keyword detection...")
        print(f"Listening for: '{self.config['model_info']['output_classes'][1]}'")
        print(f"Sample rate: {self.sample_rate} Hz")
        print(f"Detection threshold: {self.config['model_info']['threshold']}")
        print("Press Ctrl+C to stop")
        
        # Start detection worker thread
        detection_thread = threading.Thread(target=self.detection_worker)
        detection_thread.daemon = True
        detection_thread.start()
        
        # Start audio stream
        try:
            with sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                callback=self.audio_callback,
                blocksize=int(self.sample_rate * 0.1),  # 100ms blocks
                dtype=np.float32
            ):
                print("🎤 Listening...")
                while self.is_listening:
                    time.sleep(0.1)
                    
        except KeyboardInterrupt:
            print("\nStopping keyword detection...")
        except Exception as e:
            print(f"Error in audio stream: {e}")
        finally:
            self.stop_listening()
    
    def stop_listening(self):
        """Stop keyword detection."""
        self.is_listening = False
        print("Keyword detection stopped")
        
        # Print statistics
        if self.processing_times:
            avg_time = np.mean(self.processing_times)
            print(f"Average processing time: {avg_time*1000:.1f}ms")
            print(f"Total detections: {self.detection_count}")
            if self.last_detection_time:
                print(f"Last detection: {self.last_detection_time}")
        
        # Close logging session
        self.logger.close()
    
    def test_single_audio(self, audio_file):
        """Test detection on a single audio file."""
        print(f"Testing detection on {audio_file}")
        
        # Load audio file
        audio, _ = librosa.load(audio_file, sr=self.sample_rate)
        
        # Detect keyword
        is_keyword, confidence = self.detect_keyword(audio)
        
        print(f"File: {audio_file}")
        print(f"Keyword detected: {is_keyword}")
        print(f"Confidence: {confidence:.3f}")
        
        # Log test result
        self.logger.detect_logger.info(f"File test: {audio_file}, Detected: {is_keyword}, Confidence: {confidence:.3f}")
        
        return is_keyword, confidence

def beep_callback(confidence):
    """Simple callback that prints a beep when keyword is detected."""
    print(f"🔊 BEEP! Keyword confidence: {confidence:.3f}")

def main():
    print("=== REAL-TIME KEYWORD DETECTION ===")
    
    # Model paths
    models_dir = Path(__file__).parent.parent / "models"
    model_path = models_dir / "model_torchscript.pt"
    config_path = models_dir / "inference_config.json"
    
    # Check if files exist
    if not model_path.exists():
        print(f"Error: Model not found at {model_path}")
        print("Please export a model first using 'python scripts/export_model.py'")
        
        # Try alternative model files
        alternatives = [
            models_dir / "model_quantized.pt",
            models_dir / "best_model.pth"
        ]
        
        for alt_path in alternatives:
            if alt_path.exists():
                print(f"Using alternative model: {alt_path}")
                model_path = alt_path
                break
        else:
            return
    
    # Initialize detector
    try:
        detector = KeywordDetector(model_path, config_path)
    except Exception as e:
        print(f"Error initializing detector: {e}")
        return
    
    print("\nOptions:")
    print("1. Real-time detection")
    print("2. Test on audio file")
    
    choice = input("Choose option (1-2): ").strip()
    
    if choice == "1":
        # Real-time detection
        detector.start_listening(callback=beep_callback)
    
    elif choice == "2":
        # Test on file
        audio_file = input("Enter path to audio file: ").strip()
        if Path(audio_file).exists():
            detector.test_single_audio(audio_file)
        else:
            print("File not found!")
    
    else:
        print("Invalid choice")

if __name__ == "__main__":
    main()