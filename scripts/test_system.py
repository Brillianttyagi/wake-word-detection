#!/usr/bin/env python3
"""
System testing and performance optimization script.
Tests the complete keyword detection pipeline and provides optimization recommendations.
"""

import torch
import numpy as np
import time
import sys
import psutil
import platform
from pathlib import Path
import json
import matplotlib.pyplot as plt

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from utils.model import create_model, count_parameters
from utils.audio_preprocessing import AudioPreprocessor, create_dataset

class SystemTester:
    def __init__(self):
        self.results = {}
        self.models_dir = Path(__file__).parent.parent / "models"
        self.data_dir = Path(__file__).parent.parent / "data"
        
    def test_system_info(self):
        """Test and display system information."""
        print("=== SYSTEM INFORMATION ===")
        
        info = {
            'platform': platform.platform(),
            'processor': platform.processor(),
            'cpu_count': psutil.cpu_count(),
            'memory_gb': psutil.virtual_memory().total / (1024**3),
            'pytorch_version': torch.__version__,
            'cuda_available': torch.cuda.is_available()
        }
        
        for key, value in info.items():
            print(f"{key}: {value}")
        
        self.results['system_info'] = info
        return info
    
    def test_model_architectures(self):
        """Compare different model architectures."""
        print("\n=== MODEL ARCHITECTURE COMPARISON ===")
        
        models = {}
        
        # Test standard model
        print("Testing standard model...")
        model_std = create_model('standard')
        models['standard'] = {
            'model': model_std,
            'parameters': count_parameters(model_std),
            'inference_times': []
        }
        
        # Test compact model
        print("Testing compact model...")
        model_compact = create_model('compact')
        models['compact'] = {
            'model': model_compact,
            'parameters': count_parameters(model_compact),
            'inference_times': []
        }
        
        # Benchmark inference times
        dummy_input = torch.randn(1, 13, 32)
        
        for name, model_info in models.items():
            model = model_info['model']
            model.eval()
            
            print(f"\nBenchmarking {name} model...")
            
            # Warmup
            for _ in range(10):
                with torch.no_grad():
                    _ = model(dummy_input)
            
            # Actual timing
            times = []
            for _ in range(100):
                start = time.time()
                with torch.no_grad():
                    _ = model(dummy_input)
                end = time.time()
                times.append((end - start) * 1000)  # Convert to ms
            
            model_info['inference_times'] = times
            avg_time = np.mean(times)
            std_time = np.std(times)
            
            print(f"  Parameters: {model_info['parameters']:,}")
            print(f"  Avg inference time: {avg_time:.2f} ± {std_time:.2f} ms")
            print(f"  Min/Max: {min(times):.2f}/{max(times):.2f} ms")
        
        self.results['models'] = models
        return models
    
    def test_preprocessing_performance(self):
        """Test preprocessing pipeline performance."""
        print("\n=== PREPROCESSING PERFORMANCE ===")
        
        preprocessor = AudioPreprocessor()
        
        # Generate dummy audio
        sample_rate = 16000
        duration = 2.0
        dummy_audio = np.random.random(int(sample_rate * duration)).astype(np.float32)
        
        # Test MFCC extraction
        times = []
        for _ in range(100):
            start = time.time()
            _ = preprocessor.extract_mfcc(dummy_audio)
            end = time.time()
            times.append((end - start) * 1000)
        
        avg_time = np.mean(times)
        std_time = np.std(times)
        
        print(f"MFCC extraction:")
        print(f"  Avg time: {avg_time:.2f} ± {std_time:.2f} ms")
        print(f"  Min/Max: {min(times):.2f}/{max(times):.2f} ms")
        
        self.results['preprocessing'] = {
            'avg_time_ms': avg_time,
            'std_time_ms': std_time,
            'min_time_ms': min(times),
            'max_time_ms': max(times)
        }
        
        return times
    
    def test_memory_usage(self):
        """Test memory usage of the system."""
        print("\n=== MEMORY USAGE TEST ===")
        
        # Get baseline memory
        process = psutil.Process()
        baseline_memory = process.memory_info().rss / 1024 / 1024  # MB
        
        print(f"Baseline memory: {baseline_memory:.1f} MB")
        
        # Load model and test memory
        if (self.models_dir / "model_torchscript.pt").exists():
            model_path = self.models_dir / "model_torchscript.pt"
            model = torch.jit.load(model_path, map_location='cpu')
            
            model_memory = process.memory_info().rss / 1024 / 1024
            print(f"With model loaded: {model_memory:.1f} MB")
            print(f"Model memory usage: {model_memory - baseline_memory:.1f} MB")
            
            self.results['memory'] = {
                'baseline_mb': baseline_memory,
                'with_model_mb': model_memory,
                'model_usage_mb': model_memory - baseline_memory
            }
            
            return model_memory - baseline_memory
        else:
            print("No exported model found for memory testing")
            return 0
    
    def test_data_quality(self):
        """Test the quality of training data."""
        print("\n=== DATA QUALITY TEST ===")
        
        if not (self.data_dir / "aipoc").exists() or not (self.data_dir / "other").exists():
            print("No training data found. Skipping data quality test.")
            return
        
        aipoc_files = list((self.data_dir / "aipoc").glob("*.wav"))
        other_files = list((self.data_dir / "other").glob("*.wav"))
        
        print(f"Keyword samples: {len(aipoc_files)}")
        print(f"Other samples: {len(other_files)}")
        
        data_balance = len(aipoc_files) / (len(aipoc_files) + len(other_files))
        print(f"Data balance: {data_balance:.2f} (0.5 is perfect)")
        
        # Recommend data collection if needed
        if len(aipoc_files) < 50:
            print("⚠️  WARNING: Consider collecting more keyword samples (recommended: 100+)")
        
        if len(other_files) < 50:
            print("⚠️  WARNING: Consider collecting more background samples (recommended: 100+)")
        
        if abs(data_balance - 0.5) > 0.2:
            print("⚠️  WARNING: Dataset is imbalanced. Consider collecting more samples for the minority class.")
        
        self.results['data_quality'] = {
            'aipoc_samples': len(aipoc_files),
            'other_samples': len(other_files),
            'balance': data_balance,
            'total_samples': len(aipoc_files) + len(other_files)
        }
    
    def test_end_to_end_latency(self):
        """Test complete end-to-end detection latency."""
        print("\n=== END-TO-END LATENCY TEST ===")
        
        if not (self.models_dir / "model_torchscript.pt").exists():
            print("No exported model found. Skipping latency test.")
            return
        
        # Load model and preprocessor
        model = torch.jit.load(self.models_dir / "model_torchscript.pt", map_location='cpu')
        preprocessor = AudioPreprocessor()
        
        # Generate test audio
        sample_rate = 16000
        duration = 2.0
        test_audio = np.random.random(int(sample_rate * duration)).astype(np.float32)
        
        # Test complete pipeline
        total_times = []
        for _ in range(50):
            start = time.time()
            
            # Preprocessing
            mfcc = preprocessor.extract_mfcc(test_audio)
            mfcc_tensor = torch.FloatTensor(mfcc).unsqueeze(0)
            
            # Inference
            with torch.no_grad():
                outputs = model(mfcc_tensor)
                probabilities = torch.softmax(outputs, dim=1)
                prediction = probabilities[0, 1].item() > 0.5
            
            end = time.time()
            total_times.append((end - start) * 1000)
        
        avg_latency = np.mean(total_times)
        std_latency = np.std(total_times)
        
        print(f"End-to-end latency:")
        print(f"  Avg: {avg_latency:.2f} ± {std_latency:.2f} ms")
        print(f"  Min/Max: {min(total_times):.2f}/{max(total_times):.2f} ms")
        
        # Real-time assessment
        max_acceptable_latency = 100  # ms for real-time feel
        if avg_latency < max_acceptable_latency:
            print(f"✅ System is suitable for real-time detection")
        else:
            print(f"⚠️  Average latency exceeds {max_acceptable_latency}ms - consider optimizations")
        
        self.results['latency'] = {
            'avg_ms': avg_latency,
            'std_ms': std_latency,
            'min_ms': min(total_times),
            'max_ms': max(total_times),
            'real_time_suitable': avg_latency < max_acceptable_latency
        }
        
        return avg_latency
    
    def generate_optimization_recommendations(self):
        """Generate optimization recommendations based on test results."""
        print("\n=== OPTIMIZATION RECOMMENDATIONS ===")
        
        recommendations = []
        
        # Model size recommendations
        if 'models' in self.results:
            std_params = self.results['models']['standard']['parameters']
            compact_params = self.results['models']['compact']['parameters']
            
            if std_params > 100000:  # 100K parameters
                recommendations.append(
                    f"Consider using compact model ({compact_params:,} vs {std_params:,} parameters)"
                )
        
        # Memory recommendations
        if 'memory' in self.results:
            if self.results['memory']['model_usage_mb'] > 100:
                recommendations.append(
                    "High memory usage - consider model quantization"
                )
        
        # Latency recommendations
        if 'latency' in self.results:
            if self.results['latency']['avg_ms'] > 50:
                recommendations.append(
                    "High latency - consider model optimization or quantization"
                )
        
        # Data recommendations
        if 'data_quality' in self.results:
            if self.results['data_quality']['total_samples'] < 200:
                recommendations.append(
                    "Collect more training data for better accuracy (recommended: 200+ samples each class)"
                )
        
        # Hardware recommendations
        if 'system_info' in self.results:
            if self.results['system_info']['memory_gb'] < 2:
                recommendations.append(
                    "Low RAM - use compact model and avoid data augmentation during inference"
                )
            
            if self.results['system_info']['cpu_count'] < 4:
                recommendations.append(
                    "Limited CPU - consider model quantization for better performance"
                )
        
        if recommendations:
            for i, rec in enumerate(recommendations, 1):
                print(f"{i}. {rec}")
        else:
            print("✅ System appears well-optimized for deployment!")
        
        self.results['recommendations'] = recommendations
        return recommendations
    
    def save_results(self, filename='test_results.json'):
        """Save test results to file."""
        output_path = self.models_dir / filename
        
        # Convert numpy arrays to lists for JSON serialization
        json_results = {}
        for key, value in self.results.items():
            if isinstance(value, dict):
                json_results[key] = {}
                for k, v in value.items():
                    if isinstance(v, np.ndarray):
                        json_results[key][k] = v.tolist()
                    elif hasattr(v, '__dict__'):
                        continue  # Skip complex objects
                    else:
                        json_results[key][k] = v
            else:
                json_results[key] = value
        
        with open(output_path, 'w') as f:
            json.dump(json_results, f, indent=2, default=str)
        
        print(f"\n✅ Test results saved to {output_path}")

def main():
    print("=== KEYWORD DETECTION SYSTEM TEST ===")
    
    tester = SystemTester()
    
    # Run all tests
    print("Running comprehensive system tests...\n")
    
    tester.test_system_info()
    tester.test_model_architectures()
    tester.test_preprocessing_performance()
    tester.test_memory_usage()
    tester.test_data_quality()
    tester.test_end_to_end_latency()
    
    # Generate recommendations
    tester.generate_optimization_recommendations()
    
    # Save results
    tester.save_results()
    
    print(f"\n🎉 System testing complete!")
    print("Review the recommendations above for optimal Raspberry Pi deployment.")

if __name__ == "__main__":
    main()