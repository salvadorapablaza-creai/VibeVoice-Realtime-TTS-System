#!/usr/bin/env python3
"""
Log Summarization Tool for VibeVoice TTS

Parses backend.jsonl logs and generates summary tables for analysis.
"""

import json
import sys
from pathlib import Path
from typing import List, Dict, Any
from collections import defaultdict
import argparse


class LogSummarizer:
    """Parse and summarize VibeVoice backend logs."""
    
    def __init__(self, log_file: Path):
        self.log_file = log_file
        self.requests = defaultdict(dict)
        self.events = []
        
    def parse_logs(self):
        """Parse JSONL log file and group by request_id."""
        if not self.log_file.exists():
            print(f"Error: Log file not found: {self.log_file}", file=sys.stderr)
            return False
        
        with open(self.log_file, 'r') as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                    self.events.append(event)
                    
                    request_id = event.get('request_id')
                    if not request_id:
                        continue
                    
                    event_type = event.get('event_type')
                    
                    # Store event data
                    if event_type == 'backend_received':
                        self.requests[request_id]['start'] = event
                        self.requests[request_id]['cfg'] = event.get('cfg')
                        self.requests[request_id]['steps'] = event.get('steps')
                        self.requests[request_id]['device'] = event.get('device')
                        self.requests[request_id]['text_length'] = event.get('text_length')
                        
                    elif event_type == 'backend_first_chunk':
                        self.requests[request_id]['first_chunk'] = event
                        
                    elif event_type == 'backend_finished':
                        self.requests[request_id]['finished'] = event
                        self.requests[request_id]['total_chunks'] = event.get('total_chunks')
                        self.requests[request_id]['total_samples'] = event.get('total_samples')
                        
                    elif event_type == 'backend_error':
                        self.requests[request_id]['error'] = event
                        
                except json.JSONDecodeError as e:
                    print(f"Warning: Failed to parse line: {line.strip()}", file=sys.stderr)
                    
        return True
    
    def calculate_metrics(self) -> List[Dict[str, Any]]:
        """Calculate metrics for each completed request."""
        metrics = []
        
        for request_id, data in self.requests.items():
            if 'start' not in data or 'finished' not in data:
                continue  # Skip incomplete requests
            
            start_ts = data['start']['timestamp']
            first_chunk_ts = data.get('first_chunk', {}).get('timestamp')
            finish_ts = data['finished']['timestamp']
            
            # Calculate TTFB
            backend_ttfb = None
            if first_chunk_ts:
                backend_ttfb = (first_chunk_ts - start_ts) * 1000  # Convert to ms
            
            # Calculate total time
            total_time = finish_ts - start_ts
            
            # Calculate chunk interval
            total_chunks = data.get('total_chunks', 0)
            avg_chunk_interval = None
            if total_chunks > 1 and first_chunk_ts:
                chunk_duration = finish_ts - first_chunk_ts
                avg_chunk_interval = (chunk_duration * 1000) / (total_chunks - 1)
            
            # Calculate audio duration
            total_samples = data.get('total_samples', 0)
            audio_duration = total_samples / 24000 if total_samples else 0
            
            metrics.append({
                'request_id': request_id,
                'cfg': data.get('cfg'),
                'steps': data.get('steps'),
                'device': data.get('device'),
                'backend_ttfb_ms': backend_ttfb,
                'total_time_s': total_time,
                'total_chunks': total_chunks,
                'avg_chunk_interval_ms': avg_chunk_interval,
                'audio_duration_s': audio_duration,
                'text_length': data.get('text_length'),
                'wall_time': data['start'].get('wall_time'),
                'error': 'error' in data
            })
        
        return sorted(metrics, key=lambda x: x['wall_time'] or '')
    
    def generate_markdown_table(self, metrics: List[Dict[str, Any]]) -> str:
        """Generate markdown table from metrics."""
        if not metrics:
            return "No completed requests found.\n"
        
        # Table header
        lines = [
            "| Request | CFG | Steps | Backend TTFB (ms) | Total Time (s) | Chunks | Avg Interval (ms) | Audio (s) | Device |",
            "|---------|-----|-------|-------------------|----------------|--------|-------------------|-----------|--------|"
        ]
        
        # Table rows
        for m in metrics:
            request_short = m['request_id'][-8:]
            cfg = f"{m['cfg']:.1f}" if m['cfg'] is not None else "-"
            steps = str(m['steps']) if m['steps'] is not None else "-"
            ttfb = f"{m['backend_ttfb_ms']:.0f}" if m['backend_ttfb_ms'] is not None else "-"
            total = f"{m['total_time_s']:.2f}" if m['total_time_s'] is not None else "-"
            chunks = str(m['total_chunks']) if m['total_chunks'] else "-"
            interval = f"{m['avg_chunk_interval_ms']:.0f}" if m['avg_chunk_interval_ms'] is not None else "-"
            audio = f"{m['audio_duration_s']:.2f}" if m['audio_duration_s'] else "-"
            device = m['device'] or "-"
            
            if m['error']:
                request_short += " ⚠️"
            
            lines.append(
                f"| {request_short} | {cfg} | {steps} | {ttfb} | {total} | "
                f"{chunks} | {interval} | {audio} | {device} |"
            )
        
        return "\n".join(lines) + "\n"
    
    def generate_csv(self, metrics: List[Dict[str, Any]]) -> str:
        """Generate CSV from metrics."""
        if not metrics:
            return "No completed requests found.\n"
        
        # CSV header
        lines = [
            "request_id,cfg,steps,backend_ttfb_ms,total_time_s,total_chunks,"
            "avg_chunk_interval_ms,audio_duration_s,text_length,device,wall_time,error"
        ]
        
        # CSV rows
        for m in metrics:
            lines.append(
                f"{m['request_id']},{m['cfg']},{m['steps']},"
                f"{m['backend_ttfb_ms'] or ''},{m['total_time_s'] or ''},"
                f"{m['total_chunks'] or ''},{m['avg_chunk_interval_ms'] or ''},"
                f"{m['audio_duration_s'] or ''},{m['text_length'] or ''},"
                f"{m['device']},{m['wall_time']},{m['error']}"
            )
        
        return "\n".join(lines) + "\n"
    
    def print_summary_stats(self, metrics: List[Dict[str, Any]]):
        """Print summary statistics."""
        if not metrics:
            print("No completed requests found.")
            return
        
        successful = [m for m in metrics if not m['error']]
        
        if not successful:
            print(f"Total requests: {len(metrics)}")
            print(f"Successful: 0")
            print(f"Errors: {len(metrics)}")
            return
        
        # Calculate averages
        avg_ttfb = sum(m['backend_ttfb_ms'] for m in successful if m['backend_ttfb_ms']) / len(successful)
        avg_total = sum(m['total_time_s'] for m in successful if m['total_time_s']) / len(successful)
        avg_chunks = sum(m['total_chunks'] for m in successful if m['total_chunks']) / len(successful)
        
        print(f"\n=== Summary Statistics ===")
        print(f"Total requests: {len(metrics)}")
        print(f"Successful: {len(successful)}")
        print(f"Errors: {len(metrics) - len(successful)}")
        print(f"\nAverages (successful requests):")
        print(f"  Backend TTFB: {avg_ttfb:.0f} ms")
        print(f"  Total Time: {avg_total:.2f} s")
        print(f"  Chunks: {avg_chunks:.0f}")
        print()


def main():
    parser = argparse.ArgumentParser(
        description='Summarize VibeVoice TTS backend logs'
    )
    parser.add_argument(
        'log_file',
        nargs='?',
        default='../app/logs/backend.jsonl',
        help='Path to backend.jsonl log file (default: ../app/logs/backend.jsonl)'
    )
    parser.add_argument(
        '-f', '--format',
        choices=['markdown', 'csv', 'both'],
        default='markdown',
        help='Output format (default: markdown)'
    )
    parser.add_argument(
        '-o', '--output',
        help='Output file (default: stdout)'
    )
    parser.add_argument(
        '--stats',
        action='store_true',
        help='Print summary statistics'
    )
    
    args = parser.parse_args()
    
    # Resolve log file path
    log_file = Path(args.log_file)
    if not log_file.is_absolute():
        # Resolve relative to script directory
        script_dir = Path(__file__).parent
        log_file = (script_dir / log_file).resolve()
    
    # Parse logs
    summarizer = LogSummarizer(log_file)
    print(f"Parsing logs from: {log_file}", file=sys.stderr)
    
    if not summarizer.parse_logs():
        sys.exit(1)
    
    print(f"Found {len(summarizer.events)} events", file=sys.stderr)
    print(f"Found {len(summarizer.requests)} requests", file=sys.stderr)
    
    # Calculate metrics
    metrics = summarizer.calculate_metrics()
    print(f"Calculated metrics for {len(metrics)} completed requests\n", file=sys.stderr)
    
    # Generate output
    output = ""
    
    if args.format in ['markdown', 'both']:
        output += "# VibeVoice TTS Performance Metrics\n\n"
        output += summarizer.generate_markdown_table(metrics)
        
    if args.format == 'both':
        output += "\n\n"
        
    if args.format in ['csv', 'both']:
        if args.format == 'both':
            output += "# CSV Format\n\n```csv\n"
        output += summarizer.generate_csv(metrics)
        if args.format == 'both':
            output += "```\n"
    
    # Write output
    if args.output:
        output_file = Path(args.output)
        output_file.write_text(output)
        print(f"Output written to: {output_file}", file=sys.stderr)
    else:
        print(output)
    
    # Print stats if requested
    if args.stats:
        summarizer.print_summary_stats(metrics)


if __name__ == '__main__':
    main()
