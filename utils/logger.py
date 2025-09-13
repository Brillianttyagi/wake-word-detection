#!/usr/bin/env python3
"""
Centralized logging utility for keyword detection system.
Tracks training, detection, performance metrics, and system events.
"""

import logging
import json
import csv
import time
from datetime import datetime
from pathlib import Path
import psutil
import platform
import sys

class KeywordLogger:
    def __init__(self, log_dir=None):
        if log_dir is None:
            log_dir = Path(__file__).parent.parent / "logs"
        else:
            log_dir = Path(log_dir)
        
        log_dir.mkdir(exist_ok=True)
        self.log_dir = log_dir
        
        # Initialize loggers
        self.setup_loggers()
        
        # Session info
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.system_info = self.get_system_info()
        
        # Metrics storage
        self.training_metrics = []
        self.detection_events = []
        self.performance_metrics = []
        
        # Log session start
        self.log_system_info()
    
    def setup_loggers(self):
        """Set up different loggers for different purposes."""
        
        # Main application logger
        self.app_logger = logging.getLogger('keyword_detection')
        self.app_logger.setLevel(logging.INFO)
        
        # Training logger
        self.train_logger = logging.getLogger('training')
        self.train_logger.setLevel(logging.INFO)
        
        # Detection logger  
        self.detect_logger = logging.getLogger('detection')
        self.detect_logger.setLevel(logging.INFO)
        
        # Performance logger
        self.perf_logger = logging.getLogger('performance')
        self.perf_logger.setLevel(logging.INFO)
        
        # Create formatters
        detailed_formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        
        simple_formatter = logging.Formatter(
            '%(asctime)s - %(levelname)s - %(message)s'
        )
        
        # File handlers
        handlers = [
            (self.app_logger, 'application.log', detailed_formatter),
            (self.train_logger, 'training.log', detailed_formatter),
            (self.detect_logger, 'detection.log', detailed_formatter),
            (self.perf_logger, 'performance.log', simple_formatter)
        ]
        
        for logger, filename, formatter in handlers:
            handler = logging.FileHandler(self.log_dir / filename)
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            
            # Also add console handler for main logger
            if logger == self.app_logger:
                console_handler = logging.StreamHandler()
                console_handler.setFormatter(simple_formatter)
                console_handler.setLevel(logging.WARNING)  # Only warnings/errors to console
                logger.addHandler(console_handler)
    
    def get_system_info(self):
        """Get system information."""
        try:
            return {
                'timestamp': datetime.now().isoformat(),
                'platform': platform.platform(),
                'processor': platform.processor(),
                'python_version': sys.version,
                'cpu_count': psutil.cpu_count(),
                'memory_gb': round(psutil.virtual_memory().total / (1024**3), 2),
                'available_memory_gb': round(psutil.virtual_memory().available / (1024**3), 2),
                'cpu_percent': psutil.cpu_percent(),
                'session_id': self.session_id
            }
        except Exception as e:
            return {'error': str(e), 'timestamp': datetime.now().isoformat()}
    
    def log_system_info(self):
        """Log system information at startup."""
        self.app_logger.info(f"Session started: {self.session_id}")
        self.app_logger.info(f"System: {self.system_info}")
    
    def log_training_start(self, config):
        """Log training session start."""
        self.train_logger.info(f"Training started - Session: {self.session_id}")
        self.train_logger.info(f"Config: {json.dumps(config, indent=2)}")
        
        # Store in metrics
        self.training_metrics.append({
            'event': 'training_start',
            'timestamp': datetime.now().isoformat(),
            'session_id': self.session_id,
            'config': config
        })
    
    def log_training_epoch(self, epoch, train_loss, train_acc, val_loss, val_acc, epoch_time):
        """Log training epoch results."""
        message = (f"Epoch {epoch}: Train Loss={train_loss:.4f}, Train Acc={train_acc:.2f}%, "
                  f"Val Loss={val_loss:.4f}, Val Acc={val_acc:.2f}%, Time={epoch_time:.1f}s")
        
        self.train_logger.info(message)
        
        # Store metrics
        metric = {
            'event': 'epoch',
            'timestamp': datetime.now().isoformat(),
            'session_id': self.session_id,
            'epoch': epoch,
            'train_loss': train_loss,
            'train_accuracy': train_acc,
            'val_loss': val_loss,
            'val_accuracy': val_acc,
            'epoch_time': epoch_time
        }
        
        self.training_metrics.append(metric)
        
        # Also save to CSV for easy analysis
        self.save_training_csv(metric)
    
    def log_training_complete(self, final_metrics, model_path):
        """Log training completion."""
        self.train_logger.info(f"Training completed - Session: {self.session_id}")
        self.train_logger.info(f"Final metrics: {json.dumps(final_metrics, indent=2)}")
        self.train_logger.info(f"Model saved to: {model_path}")
        
        self.training_metrics.append({
            'event': 'training_complete',
            'timestamp': datetime.now().isoformat(),
            'session_id': self.session_id,
            'final_metrics': final_metrics,
            'model_path': str(model_path)
        })
        
        # Save complete training log
        self.save_training_summary()
    
    def log_detection_start(self, config):
        """Log detection session start."""
        self.detect_logger.info(f"Detection started - Session: {self.session_id}")
        self.detect_logger.info(f"Config: {json.dumps(config, indent=2)}")
        
        self.detection_events.append({
            'event': 'detection_start',
            'timestamp': datetime.now().isoformat(),
            'session_id': self.session_id,
            'config': config
        })
    
    def log_keyword_detection(self, confidence, audio_level=None, processing_time=None):
        """Log keyword detection event."""
        message = f"KEYWORD DETECTED! Confidence: {confidence:.3f}"
        if processing_time:
            message += f", Processing: {processing_time*1000:.1f}ms"
        if audio_level:
            message += f", Audio Level: {audio_level:.2f}"
        
        self.detect_logger.info(message)
        
        # Store event
        event = {
            'event': 'keyword_detected',
            'timestamp': datetime.now().isoformat(),
            'session_id': self.session_id,
            'confidence': confidence,
            'processing_time_ms': processing_time * 1000 if processing_time else None,
            'audio_level': audio_level
        }
        
        self.detection_events.append(event)
        self.save_detection_csv(event)
    
    def log_false_positive(self, confidence, trigger_reason=None):
        """Log potential false positive."""
        message = f"Possible false positive: Confidence={confidence:.3f}"
        if trigger_reason:
            message += f", Reason: {trigger_reason}"
        
        self.detect_logger.warning(message)
        
        self.detection_events.append({
            'event': 'false_positive',
            'timestamp': datetime.now().isoformat(),
            'session_id': self.session_id,
            'confidence': confidence,
            'trigger_reason': trigger_reason
        })
    
    def log_performance_metrics(self, processing_time, memory_usage, cpu_usage):
        """Log system performance metrics."""
        self.perf_logger.info(f"Performance: {processing_time*1000:.1f}ms, "
                             f"Memory: {memory_usage:.1f}MB, CPU: {cpu_usage:.1f}%")
        
        metric = {
            'timestamp': datetime.now().isoformat(),
            'session_id': self.session_id,
            'processing_time_ms': processing_time * 1000,
            'memory_usage_mb': memory_usage,
            'cpu_usage_percent': cpu_usage
        }
        
        self.performance_metrics.append(metric)
        
        # Save to CSV every 10 metrics
        if len(self.performance_metrics) % 10 == 0:
            self.save_performance_csv()
    
    def log_data_collection(self, sample_type, sample_count, file_path):
        """Log data collection events."""
        self.app_logger.info(f"Data collection: {sample_type}, Count: {sample_count}, File: {file_path}")
    
    def log_error(self, error_message, context=None):
        """Log error events."""
        message = f"ERROR: {error_message}"
        if context:
            message += f" Context: {context}"
        
        self.app_logger.error(message)
    
    def save_training_csv(self, metric):
        """Save training metrics to CSV."""
        csv_file = self.log_dir / f"training_metrics_{self.session_id}.csv"
        
        fieldnames = ['timestamp', 'epoch', 'train_loss', 'train_accuracy', 
                     'val_loss', 'val_accuracy', 'epoch_time']
        
        write_header = not csv_file.exists()
        
        with open(csv_file, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            
            if write_header:
                writer.writeheader()
            
            if metric['event'] == 'epoch':
                writer.writerow({
                    'timestamp': metric['timestamp'],
                    'epoch': metric['epoch'],
                    'train_loss': metric['train_loss'],
                    'train_accuracy': metric['train_accuracy'],
                    'val_loss': metric['val_loss'],
                    'val_accuracy': metric['val_accuracy'],
                    'epoch_time': metric['epoch_time']
                })
    
    def save_detection_csv(self, event):
        """Save detection events to CSV."""
        csv_file = self.log_dir / f"detections_{self.session_id}.csv"
        
        fieldnames = ['timestamp', 'event', 'confidence', 'processing_time_ms', 'audio_level']
        
        write_header = not csv_file.exists()
        
        with open(csv_file, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            
            if write_header:
                writer.writeheader()
            
            writer.writerow({
                'timestamp': event['timestamp'],
                'event': event['event'],
                'confidence': event['confidence'],
                'processing_time_ms': event.get('processing_time_ms'),
                'audio_level': event.get('audio_level')
            })
    
    def save_performance_csv(self):
        """Save performance metrics to CSV."""
        csv_file = self.log_dir / f"performance_{self.session_id}.csv"
        
        fieldnames = ['timestamp', 'processing_time_ms', 'memory_usage_mb', 'cpu_usage_percent']
        
        with open(csv_file, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            
            for metric in self.performance_metrics:
                writer.writerow({
                    'timestamp': metric['timestamp'],
                    'processing_time_ms': metric['processing_time_ms'],
                    'memory_usage_mb': metric['memory_usage_mb'],
                    'cpu_usage_percent': metric['cpu_usage_percent']
                })
    
    def save_training_summary(self):
        """Save complete training session summary."""
        summary_file = self.log_dir / f"training_summary_{self.session_id}.json"
        
        summary = {
            'session_id': self.session_id,
            'system_info': self.system_info,
            'training_metrics': self.training_metrics,
            'total_epochs': len([m for m in self.training_metrics if m['event'] == 'epoch']),
            'best_val_accuracy': max([m['val_accuracy'] for m in self.training_metrics 
                                     if m['event'] == 'epoch'], default=0),
            'final_train_loss': None,
            'final_val_loss': None
        }
        
        # Get final metrics
        epoch_metrics = [m for m in self.training_metrics if m['event'] == 'epoch']
        if epoch_metrics:
            last_epoch = epoch_metrics[-1]
            summary['final_train_loss'] = last_epoch['train_loss']
            summary['final_val_loss'] = last_epoch['val_loss']
            summary['final_train_accuracy'] = last_epoch['train_accuracy']
            summary['final_val_accuracy'] = last_epoch['val_accuracy']
        
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)
    
    def save_detection_summary(self):
        """Save detection session summary."""
        summary_file = self.log_dir / f"detection_summary_{self.session_id}.json"
        
        keyword_detections = [e for e in self.detection_events if e['event'] == 'keyword_detected']
        false_positives = [e for e in self.detection_events if e['event'] == 'false_positive']
        
        if keyword_detections:
            avg_confidence = sum(e['confidence'] for e in keyword_detections) / len(keyword_detections)
            avg_processing_time = sum(e.get('processing_time_ms', 0) for e in keyword_detections) / len(keyword_detections)
        else:
            avg_confidence = 0
            avg_processing_time = 0
        
        summary = {
            'session_id': self.session_id,
            'system_info': self.system_info,
            'total_detections': len(keyword_detections),
            'false_positives': len(false_positives),
            'avg_confidence': avg_confidence,
            'avg_processing_time_ms': avg_processing_time,
            'detection_events': self.detection_events,
            'performance_metrics': self.performance_metrics
        }
        
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)
    
    def close(self):
        """Close logging session."""
        self.app_logger.info(f"Session ended: {self.session_id}")
        
        # Save final summaries
        if self.training_metrics:
            self.save_training_summary()
        
        if self.detection_events:
            self.save_detection_summary()
        
        if self.performance_metrics:
            self.save_performance_csv()

# Global logger instance
_global_logger = None

def get_logger():
    """Get global logger instance."""
    global _global_logger
    if _global_logger is None:
        _global_logger = KeywordLogger()
    return _global_logger

def set_log_dir(log_dir):
    """Set custom log directory."""
    global _global_logger
    _global_logger = KeywordLogger(log_dir)