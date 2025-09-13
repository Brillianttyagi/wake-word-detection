# Raspberry Pi Deployment Guide

This guide will help you deploy the keyword detection system on a Raspberry Pi.

## Prerequisites

### Hardware Requirements
- Raspberry Pi 3B+ or newer (4GB RAM recommended)
- USB microphone or audio HAT
- MicroSD card (16GB+)

### Software Requirements
- Raspberry Pi OS (Bullseye or newer)
- Python 3.8+
- Audio drivers for your microphone

## Installation Steps

### 1. Prepare the Raspberry Pi

```bash
# Update system
sudo apt update && sudo apt upgrade -y

# Install system dependencies
sudo apt install -y python3-pip python3-venv portaudio19-dev python3-dev gcc

# Install audio libraries
sudo apt install -y alsa-utils pulseaudio pulseaudio-utils

# Test audio (optional)
arecord -l  # List audio devices
```

### 2. Set Up Python Environment

```bash
# Create virtual environment
python3 -m venv keyword_detection_env
source keyword_detection_env/bin/activate

# Install PyTorch (CPU version for Raspberry Pi)
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# Install other requirements
pip3 install librosa sounddevice numpy scipy scikit-learn matplotlib
```

### 3. Deploy the Model

Copy the following files from your training computer to the Raspberry Pi:

```bash
# Required files:
keyword_detection/
├── models/
│   ├── model_torchscript.pt        # Exported model
│   ├── inference_config.json       # Model configuration
│   └── model_quantized.pt         # (Optional) Quantized model
├── scripts/
│   └── detect_keyword.py          # Detection script
└── utils/
    └── audio_preprocessing.py      # Preprocessing utilities
```

### 4. Configure Audio

```bash
# Test microphone
python3 -c "import sounddevice as sd; print(sd.query_devices())"

# If needed, set default audio device
export PULSE_AUDIO_DEVICE="your_device_id"
```

### 5. Run Detection

```bash
# Navigate to project directory
cd keyword_detection

# Run real-time detection
python3 scripts/detect_keyword.py
```

## Performance Optimization

### For Better Performance:

1. **Use Quantized Model**
   - Use `model_quantized.pt` instead of `model_torchscript.pt`
   - Significantly reduces memory usage and improves speed

2. **Audio Settings**
   ```bash
   # Reduce audio buffer size for lower latency
   export PULSE_AUDIO_BUFFER_SIZE=512
   ```

3. **CPU Governor**
   ```bash
   # Set CPU to performance mode
   echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
   ```

4. **Memory Optimization**
   ```bash
   # Increase GPU memory split for more system RAM
   sudo raspi-config
   # Advanced Options -> Memory Split -> 16
   ```

## Troubleshooting

### Common Issues:

1. **"No audio device found"**
   ```bash
   # Check audio devices
   arecord -l
   lsusb  # For USB microphones
   
   # Restart audio services
   pulseaudio --kill
   pulseaudio --start
   ```

2. **"Permission denied" for audio**
   ```bash
   # Add user to audio group
   sudo usermod -a -G audio $USER
   # Logout and login again
   ```

3. **High CPU usage**
   - Use quantized model
   - Increase detection threshold
   - Reduce audio sampling rate (if acceptable)

4. **Poor detection accuracy**
   - Check microphone placement
   - Adjust detection threshold in config
   - Ensure training data matches deployment environment

### Performance Monitoring

```bash
# Monitor system resources
htop

# Monitor detection script
python3 scripts/detect_keyword.py --verbose

# Test system performance
python3 scripts/test_system.py
```

## Configuration

Edit `models/inference_config.json` to adjust:

- `threshold`: Detection sensitivity (0.1-0.9)
- `sample_rate`: Audio sampling rate
- Audio preprocessing parameters

## Auto-Start on Boot (Optional)

Create a systemd service:

```bash
# Create service file
sudo nano /etc/systemd/system/keyword-detection.service
```

Add content:
```ini
[Unit]
Description=Keyword Detection Service
After=network.target sound.target

[Service]
Type=simple
User=pi
WorkingDirectory=/home/pi/keyword_detection
ExecStart=/home/pi/keyword_detection_env/bin/python scripts/detect_keyword.py
Restart=always
RestartSec=5
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
```

Enable and start:
```bash
sudo systemctl enable keyword-detection.service
sudo systemctl start keyword-detection.service

# Check status
sudo systemctl status keyword-detection.service

# View logs
sudo journalctl -u keyword-detection.service -f
```

## Security Considerations

1. **Network Isolation**: The system works completely offline
2. **File Permissions**: Ensure model files are read-only
3. **Audio Privacy**: Audio is processed locally and not stored
4. **Updates**: Regularly update the system for security patches

## Expected Performance

On a Raspberry Pi 4 (4GB):
- Detection latency: 20-50ms
- CPU usage: 10-30%
- Memory usage: 100-200MB
- Accuracy: 90%+ (with good training data)

## Support

For issues and improvements:
1. Check the troubleshooting section above
2. Run system tests: `python3 scripts/test_system.py`
3. Review logs for error messages
4. Verify training data quality