#!/usr/bin/env python3
"""
Log analysis tool for keyword detection system.
Analyzes training performance, detection accuracy, and system performance.
"""

import json
import csv
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
import argparse
import sys

class LogAnalyzer:
    def __init__(self, logs_dir=None):
        if logs_dir is None:
            logs_dir = Path(__file__).parent.parent / "logs"
        else:
            logs_dir = Path(logs_dir)
        
        self.logs_dir = logs_dir
        
        if not self.logs_dir.exists():
            print(f"Logs directory not found: {logs_dir}")
            print("No logs to analyze yet. Run training or detection first.")
            sys.exit(1)
        
        self.session_data = {}
        self.load_all_sessions()
    
    def load_all_sessions(self):
        """Load all session data from log files."""
        print(f"Loading logs from: {self.logs_dir}")
        
        # Load training summaries
        training_summaries = list(self.logs_dir.glob("training_summary_*.json"))
        detection_summaries = list(self.logs_dir.glob("detection_summary_*.json"))
        
        print(f"Found {len(training_summaries)} training sessions")
        print(f"Found {len(detection_summaries)} detection sessions")
        
        # Load training sessions
        for summary_file in training_summaries:
            try:
                with open(summary_file, 'r') as f:
                    data = json.load(f)
                    session_id = data['session_id']
                    self.session_data[session_id] = {
                        'type': 'training',
                        'data': data,
                        'csv_files': self._find_csv_files(session_id)
                    }
            except Exception as e:
                print(f"Error loading {summary_file}: {e}")
        
        # Load detection sessions
        for summary_file in detection_summaries:
            try:
                with open(summary_file, 'r') as f:
                    data = json.load(f)
                    session_id = data['session_id']
                    self.session_data[session_id] = {
                        'type': 'detection',
                        'data': data,
                        'csv_files': self._find_csv_files(session_id)
                    }
            except Exception as e:
                print(f"Error loading {summary_file}: {e}")
    
    def _find_csv_files(self, session_id):
        """Find CSV files for a session."""
        csv_files = {}
        
        # Training metrics
        training_csv = self.logs_dir / f"training_metrics_{session_id}.csv"
        if training_csv.exists():
            csv_files['training'] = training_csv
        
        # Detection events
        detection_csv = self.logs_dir / f"detections_{session_id}.csv"
        if detection_csv.exists():
            csv_files['detections'] = detection_csv
        
        # Performance metrics
        performance_csv = self.logs_dir / f"performance_{session_id}.csv"
        if performance_csv.exists():
            csv_files['performance'] = performance_csv
        
        return csv_files
    
    def analyze_training_sessions(self):
        """Analyze training session performance."""
        print("\n" + "="*60)
        print("TRAINING SESSION ANALYSIS")
        print("="*60)
        
        training_sessions = {k: v for k, v in self.session_data.items() if v['type'] == 'training'}
        
        if not training_sessions:
            print("No training sessions found.")
            return
        
        # Summary table
        print("\nTraining Sessions Summary:")
        print("-" * 80)
        print(f"{'Session ID':<20} {'Epochs':<8} {'Best Val Acc':<12} {'Final Train Loss':<16} {'Final Val Loss':<14}")
        print("-" * 80)
        
        for session_id, session in training_sessions.items():
            data = session['data']
            epochs = data.get('total_epochs', 'N/A')
            best_acc = data.get('best_val_accuracy', 0)
            final_train_loss = data.get('final_train_loss', 'N/A')
            final_val_loss = data.get('final_val_loss', 'N/A')
            
            print(f"{session_id:<20} {epochs:<8} {best_acc:<12.2f} {final_train_loss:<16} {final_val_loss:<14}")
        
        # Plot training curves for latest session
        latest_session = max(training_sessions.keys())
        self.plot_training_curves(latest_session)
        
        # Training recommendations
        self._analyze_training_performance(training_sessions)
    
    def plot_training_curves(self, session_id):
        """Plot training curves for a session."""
        session = self.session_data[session_id]
        
        if 'training' not in session['csv_files']:
            print(f"No training CSV data for session {session_id}")
            return
        
        try:
            df = pd.read_csv(session['csv_files']['training'])
            
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
            
            # Loss curves
            ax1.plot(df['epoch'], df['train_loss'], label='Training Loss', marker='o')
            ax1.plot(df['epoch'], df['val_loss'], label='Validation Loss', marker='s')
            ax1.set_xlabel('Epoch')
            ax1.set_ylabel('Loss')
            ax1.set_title(f'Training Loss - Session {session_id}')
            ax1.legend()
            ax1.grid(True)
            
            # Accuracy curves
            ax2.plot(df['epoch'], df['train_accuracy'], label='Training Accuracy', marker='o')
            ax2.plot(df['epoch'], df['val_accuracy'], label='Validation Accuracy', marker='s')
            ax2.set_xlabel('Epoch')
            ax2.set_ylabel('Accuracy (%)')
            ax2.set_title(f'Training Accuracy - Session {session_id}')
            ax2.legend()
            ax2.grid(True)
            
            plt.tight_layout()
            
            # Save plot
            plot_file = self.logs_dir / f"training_curves_{session_id}.png"
            plt.savefig(plot_file, dpi=300, bbox_inches='tight')
            print(f"Training curves saved to: {plot_file}")
            
            plt.show()
            
        except Exception as e:
            print(f"Error plotting training curves: {e}")
    
    def analyze_detection_sessions(self):
        """Analyze detection session performance."""
        print("\n" + "="*60)
        print("DETECTION SESSION ANALYSIS")
        print("="*60)
        
        detection_sessions = {k: v for k, v in self.session_data.items() if v['type'] == 'detection'}
        
        if not detection_sessions:
            print("No detection sessions found.")
            return
        
        # Summary table
        print("\nDetection Sessions Summary:")
        print("-" * 90)
        print(f"{'Session ID':<20} {'Total Detections':<16} {'False Positives':<16} {'Avg Confidence':<15} {'Avg Processing Time':<20}")
        print("-" * 90)
        
        for session_id, session in detection_sessions.items():
            data = session['data']
            total_det = data.get('total_detections', 0)
            false_pos = data.get('false_positives', 0)
            avg_conf = data.get('avg_confidence', 0)
            avg_time = data.get('avg_processing_time_ms', 0)
            
            print(f"{session_id:<20} {total_det:<16} {false_pos:<16} {avg_conf:<15.3f} {avg_time:<20.1f}")
        
        # Detailed analysis for latest session
        if detection_sessions:
            latest_session = max(detection_sessions.keys())
            self.analyze_detection_patterns(latest_session)
    
    def analyze_detection_patterns(self, session_id):
        """Analyze detection patterns for a session."""
        session = self.session_data[session_id]
        
        if 'detections' not in session['csv_files']:
            print(f"No detection CSV data for session {session_id}")
            return
        
        try:
            df = pd.read_csv(session['csv_files']['detections'])
            
            # Convert timestamp to datetime
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            
            # Detection statistics
            keyword_detections = df[df['event'] == 'keyword_detected']
            false_positives = df[df['event'] == 'false_positive']
            
            print(f"\nDetection Analysis for Session {session_id}:")
            print(f"Total keyword detections: {len(keyword_detections)}")
            print(f"Total false positives: {len(false_positives)}")
            
            if len(keyword_detections) > 0:
                print(f"Average confidence: {keyword_detections['confidence'].mean():.3f}")
                print(f"Confidence range: {keyword_detections['confidence'].min():.3f} - {keyword_detections['confidence'].max():.3f}")
                
                # Plot detection timeline
                self.plot_detection_timeline(keyword_detections, session_id)
                
                # Plot confidence distribution
                self.plot_confidence_distribution(keyword_detections, session_id)
            
        except Exception as e:
            print(f"Error analyzing detection patterns: {e}")
    
    def plot_detection_timeline(self, detections_df, session_id):
        """Plot detection timeline."""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Plot detections over time
        times = detections_df['timestamp']
        confidences = detections_df['confidence']
        
        ax.scatter(times, confidences, alpha=0.6, s=50)
        ax.set_xlabel('Time')
        ax.set_ylabel('Confidence')
        ax.set_title(f'Detection Timeline - Session {session_id}')
        ax.grid(True, alpha=0.3)
        
        # Rotate x-axis labels
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        # Save plot
        plot_file = self.logs_dir / f"detection_timeline_{session_id}.png"
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        print(f"Detection timeline saved to: {plot_file}")
        
        plt.show()
    
    def plot_confidence_distribution(self, detections_df, session_id):
        """Plot confidence score distribution."""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        confidences = detections_df['confidence']
        
        ax.hist(confidences, bins=20, alpha=0.7, edgecolor='black')
        ax.axvline(confidences.mean(), color='red', linestyle='--', label=f'Mean: {confidences.mean():.3f}')
        ax.set_xlabel('Confidence Score')
        ax.set_ylabel('Frequency')
        ax.set_title(f'Confidence Distribution - Session {session_id}')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save plot
        plot_file = self.logs_dir / f"confidence_distribution_{session_id}.png"
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        print(f"Confidence distribution saved to: {plot_file}")
        
        plt.show()
    
    def analyze_system_performance(self):
        """Analyze system performance metrics."""
        print("\n" + "="*60)
        print("SYSTEM PERFORMANCE ANALYSIS")
        print("="*60)
        
        # Find sessions with performance data
        perf_sessions = []
        for session_id, session in self.session_data.items():
            if 'performance' in session['csv_files']:
                perf_sessions.append(session_id)
        
        if not perf_sessions:
            print("No performance data found.")
            return
        
        latest_session = max(perf_sessions)
        
        try:
            df = pd.read_csv(self.session_data[latest_session]['csv_files']['performance'])
            
            print(f"\nPerformance Analysis for Session {latest_session}:")
            print(f"Average processing time: {df['processing_time_ms'].mean():.1f} ± {df['processing_time_ms'].std():.1f} ms")
            print(f"Average memory usage: {df['memory_usage_mb'].mean():.1f} ± {df['memory_usage_mb'].std():.1f} MB")
            print(f"Average CPU usage: {df['cpu_usage_percent'].mean():.1f} ± {df['cpu_usage_percent'].std():.1f} %")
            
            # Performance over time plot
            self.plot_performance_metrics(df, latest_session)
            
        except Exception as e:
            print(f"Error analyzing performance: {e}")
    
    def plot_performance_metrics(self, perf_df, session_id):
        """Plot performance metrics over time."""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # Convert timestamp if needed
        perf_df['timestamp'] = pd.to_datetime(perf_df['timestamp'])
        
        # Processing time
        ax1.plot(perf_df['timestamp'], perf_df['processing_time_ms'])
        ax1.set_title('Processing Time')
        ax1.set_ylabel('Time (ms)')
        ax1.grid(True)
        
        # Memory usage
        ax2.plot(perf_df['timestamp'], perf_df['memory_usage_mb'], color='orange')
        ax2.set_title('Memory Usage')
        ax2.set_ylabel('Memory (MB)')
        ax2.grid(True)
        
        # CPU usage
        ax3.plot(perf_df['timestamp'], perf_df['cpu_usage_percent'], color='green')
        ax3.set_title('CPU Usage')
        ax3.set_ylabel('CPU (%)')
        ax3.grid(True)
        
        # Processing time histogram
        ax4.hist(perf_df['processing_time_ms'], bins=30, alpha=0.7, color='purple')
        ax4.set_title('Processing Time Distribution')
        ax4.set_xlabel('Time (ms)')
        ax4.set_ylabel('Frequency')
        ax4.grid(True)
        
        plt.tight_layout()
        
        # Save plot
        plot_file = self.logs_dir / f"performance_metrics_{session_id}.png"
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        print(f"Performance metrics saved to: {plot_file}")
        
        plt.show()
    
    def _analyze_training_performance(self, training_sessions):
        """Provide training performance recommendations."""
        print("\n" + "="*40)
        print("TRAINING RECOMMENDATIONS")
        print("="*40)
        
        recommendations = []
        
        for session_id, session in training_sessions.items():
            data = session['data']
            
            best_val_acc = data.get('best_val_accuracy', 0)
            final_train_loss = data.get('final_train_loss', float('inf'))
            final_val_loss = data.get('final_val_loss', float('inf'))
            
            # Check for overfitting
            if final_train_loss < final_val_loss * 0.7:
                recommendations.append(f"Session {session_id}: Possible overfitting detected")
            
            # Check accuracy
            if best_val_acc < 80:
                recommendations.append(f"Session {session_id}: Low validation accuracy ({best_val_acc:.1f}%) - consider more data or different model")
            elif best_val_acc > 95:
                recommendations.append(f"Session {session_id}: Very high accuracy ({best_val_acc:.1f}%) - check for data leakage")
        
        if recommendations:
            for rec in recommendations:
                print(f"⚠️  {rec}")
        else:
            print("✅ No major training issues detected")
    
    def generate_report(self, output_file=None):
        """Generate comprehensive analysis report."""
        if output_file is None:
            output_file = self.logs_dir / f"analysis_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        
        with open(output_file, 'w') as f:
            f.write("KEYWORD DETECTION SYSTEM - LOG ANALYSIS REPORT\n")
            f.write("=" * 60 + "\n")
            f.write(f"Generated: {datetime.now()}\n")
            f.write(f"Logs Directory: {self.logs_dir}\n\n")
            
            # Session summary
            f.write("SESSION SUMMARY\n")
            f.write("-" * 30 + "\n")
            training_count = sum(1 for s in self.session_data.values() if s['type'] == 'training')
            detection_count = sum(1 for s in self.session_data.values() if s['type'] == 'detection')
            f.write(f"Total Training Sessions: {training_count}\n")
            f.write(f"Total Detection Sessions: {detection_count}\n\n")
            
            # Latest performance
            if self.session_data:
                latest_session_id = max(self.session_data.keys())
                latest_session = self.session_data[latest_session_id]
                f.write(f"LATEST SESSION: {latest_session_id}\n")
                f.write("-" * 30 + "\n")
                f.write(f"Type: {latest_session['type']}\n")
                
                if latest_session['type'] == 'training':
                    data = latest_session['data']
                    f.write(f"Best Validation Accuracy: {data.get('best_val_accuracy', 0):.2f}%\n")
                    f.write(f"Total Epochs: {data.get('total_epochs', 'N/A')}\n")
                elif latest_session['type'] == 'detection':
                    data = latest_session['data']
                    f.write(f"Total Detections: {data.get('total_detections', 0)}\n")
                    f.write(f"False Positives: {data.get('false_positives', 0)}\n")
                    f.write(f"Average Confidence: {data.get('avg_confidence', 0):.3f}\n")
        
        print(f"\n✅ Analysis report saved to: {output_file}")

def main():
    parser = argparse.ArgumentParser(description='Analyze keyword detection logs')
    parser.add_argument('--logs-dir', help='Path to logs directory')
    parser.add_argument('--training', action='store_true', help='Analyze training sessions only')
    parser.add_argument('--detection', action='store_true', help='Analyze detection sessions only')
    parser.add_argument('--performance', action='store_true', help='Analyze performance metrics only')
    parser.add_argument('--report', action='store_true', help='Generate comprehensive report')
    
    args = parser.parse_args()
    
    analyzer = LogAnalyzer(args.logs_dir)
    
    if args.training or (not args.training and not args.detection and not args.performance):
        analyzer.analyze_training_sessions()
    
    if args.detection or (not args.training and not args.detection and not args.performance):
        analyzer.analyze_detection_sessions()
    
    if args.performance or (not args.training and not args.detection and not args.performance):
        analyzer.analyze_system_performance()
    
    if args.report:
        analyzer.generate_report()

if __name__ == "__main__":
    main()