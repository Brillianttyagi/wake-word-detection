#!/usr/bin/env python3
"""
Export trained PyTorch model to formats optimized for Raspberry Pi deployment.
Supports TorchScript and ONNX export.
"""

import torch
import torch.nn as nn
import sys
import pickle
from pathlib import Path
import numpy as np

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from utils.model import create_model
from utils.audio_preprocessing import AudioPreprocessor

class ModelExporter:
    def __init__(self, model_path, preprocessor_path=None):
        self.model_path = Path(model_path)
        self.preprocessor_path = Path(preprocessor_path) if preprocessor_path else None
        self.model = None
        self.preprocessor = None
        
        self.load_model()
        if self.preprocessor_path:
            self.load_preprocessor()
    
    def load_model(self):
        """Load the trained PyTorch model."""
        print(f"Loading model from {self.model_path}")
        
        checkpoint = torch.load(self.model_path, map_location='cpu')
        model_type = checkpoint.get('model_type', 'standard')
        
        # Create model architecture
        self.model = create_model(model_type)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        print(f"Model loaded successfully ({model_type})")
        
    def load_preprocessor(self):
        """Load the preprocessor."""
        print(f"Loading preprocessor from {self.preprocessor_path}")
        
        with open(self.preprocessor_path, 'rb') as f:
            self.preprocessor = pickle.load(f)
        
        print("Preprocessor loaded successfully")
    
    def export_torchscript(self, output_path, optimize=True):
        """Export model to TorchScript format."""
        print("Exporting to TorchScript...")
        
        # Create dummy input for tracing
        dummy_input = torch.randn(1, 13, 32)  # (batch_size, n_mfcc, time_frames)
        
        # Trace the model
        traced_model = torch.jit.trace(self.model, dummy_input)
        
        if optimize:
            # Optimize for mobile/embedded deployment
            traced_model = torch.jit.optimize_for_inference(traced_model)
            print("Model optimized for inference")
        
        # Save the traced model
        output_path = Path(output_path)
        traced_model.save(output_path)
        
        print(f"TorchScript model saved to {output_path}")
        
        # Test the exported model
        self._test_torchscript_model(output_path, dummy_input)
        
        return output_path
    
    def export_onnx(self, output_path, opset_version=11):
        """Export model to ONNX format."""
        try:
            import onnx
        except ImportError:
            print("ONNX not installed. Install with: pip install onnx")
            return None
        
        print("Exporting to ONNX...")
        
        # Create dummy input
        dummy_input = torch.randn(1, 13, 32)
        
        # Export to ONNX
        output_path = Path(output_path)
        torch.onnx.export(
            self.model,
            dummy_input,
            output_path,
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={
                'input': {0: 'batch_size'},
                'output': {0: 'batch_size'}
            }
        )
        
        print(f"ONNX model saved to {output_path}")
        
        # Verify ONNX model
        self._verify_onnx_model(output_path)
        
        return output_path
    
    def quantize_model(self, output_path):
        """Apply dynamic quantization to reduce model size."""
        print("Applying dynamic quantization...")
        
        # Apply dynamic quantization
        quantized_model = torch.quantization.quantize_dynamic(
            self.model,
            {nn.Linear, nn.Conv2d},
            dtype=torch.qint8
        )
        
        # Save quantized model
        output_path = Path(output_path)
        traced_quantized = torch.jit.trace(quantized_model, torch.randn(1, 13, 32))
        traced_quantized.save(output_path)
        
        print(f"Quantized model saved to {output_path}")
        
        # Compare model sizes
        original_size = self.model_path.stat().st_size / 1024 / 1024  # MB
        quantized_size = output_path.stat().st_size / 1024 / 1024  # MB
        
        print(f"Original model size: {original_size:.2f} MB")
        print(f"Quantized model size: {quantized_size:.2f} MB")
        print(f"Size reduction: {((original_size - quantized_size) / original_size) * 100:.1f}%")
        
        return output_path
    
    def _test_torchscript_model(self, model_path, dummy_input):
        """Test the exported TorchScript model."""
        print("Testing TorchScript model...")
        
        # Load and test
        loaded_model = torch.jit.load(model_path)
        loaded_model.eval()
        
        with torch.no_grad():
            original_output = self.model(dummy_input)
            exported_output = loaded_model(dummy_input)
            
            # Check if outputs are close
            if torch.allclose(original_output, exported_output, rtol=1e-4):
                print("✓ TorchScript model test passed")
            else:
                print("✗ TorchScript model test failed - outputs differ")
    
    def _verify_onnx_model(self, model_path):
        """Verify the exported ONNX model."""
        try:
            import onnx
            
            print("Verifying ONNX model...")
            onnx_model = onnx.load(model_path)
            onnx.checker.check_model(onnx_model)
            print("✓ ONNX model verification passed")
            
        except ImportError:
            print("ONNX not available for verification")
        except Exception as e:
            print(f"✗ ONNX model verification failed: {e}")
    
    def create_inference_config(self, output_path):
        """Create a configuration file for deployment."""
        config = {
            'model_info': {
                'input_shape': [13, 32],  # (n_mfcc, time_frames) 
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
        
        import json
        with open(output_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        print(f"Inference config saved to {output_path}")

def main():
    print("=== MODEL EXPORT FOR RASPBERRY PI ===")
    
    # Model paths
    models_dir = Path(__file__).parent.parent / "models"
    model_path = models_dir / "best_model.pth"
    preprocessor_path = models_dir / "preprocessor.pkl"
    
    if not model_path.exists():
        print(f"Error: Model not found at {model_path}")
        print("Please train a model first using 'python scripts/train_model.py'")
        return
    
    # Initialize exporter
    exporter = ModelExporter(model_path, preprocessor_path)
    
    print("\nExport options:")
    print("1. TorchScript (recommended for PyTorch)")
    print("2. ONNX (cross-platform)")
    print("3. Quantized TorchScript (smallest size)")
    print("4. All formats")
    
    choice = input("Choose export format (1-4): ").strip()
    
    if choice in ['1', '4']:
        # Export TorchScript
        torchscript_path = models_dir / "model_torchscript.pt"
        exporter.export_torchscript(torchscript_path)
    
    if choice in ['2', '4']:
        # Export ONNX
        onnx_path = models_dir / "model.onnx"
        exporter.export_onnx(onnx_path)
    
    if choice in ['3', '4']:
        # Export quantized model
        quantized_path = models_dir / "model_quantized.pt"
        exporter.quantize_model(quantized_path)
    
    # Create inference config
    config_path = models_dir / "inference_config.json"
    exporter.create_inference_config(config_path)
    
    print(f"\n✓ Export complete! Files saved to {models_dir}")
    print("\nFor Raspberry Pi deployment:")
    print("1. Copy the exported model file(s) to your Raspberry Pi")
    print("2. Copy the inference_config.json file")
    print("3. Use the real-time detection script")

if __name__ == "__main__":
    main()