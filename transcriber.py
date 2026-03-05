import os
import time
import threading
import queue
from typing import Callable, Optional, List, Dict, Any
from dataclasses import dataclass
from faster_whisper import WhisperModel
import subprocess

@dataclass
class TranscriptionSegment:
    start: float
    end: float
    text: str

@dataclass
class TranscriptionResult:
    language: str
    language_probability: float
    duration: float
    segments: List[TranscriptionSegment]
    processing_time: float
    realtime_factor: float

class WhisperTranscriber:
    def __init__(self, model_path: str, device: str = "cuda", compute_type: str = "float16"):
        self.model_path = model_path
        self.device = device
        self.compute_type = compute_type
        self.model = None
        self._load_model()
    
    def _load_model(self):
        print(f"Loading Whisper model from {self.model_path}...")
        start = time.time()
        self.model = WhisperModel(
            self.model_path,
            device=self.device,
            compute_type=self.compute_type,
            cpu_threads=6,
            num_workers=4
        )
        print(f"Model loaded in {time.time() - start:.2f}s")
    
    @staticmethod
    def get_audio_duration(input_path: str) -> float:
        try:
            cmd = ['ffprobe', '-v', 'error', '-show_entries', 'format=duration', 
                   '-of', 'default=noprint_wrappers=1:nokey=1', input_path]
            result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            return float(result.stdout.strip())
        except:
            pass
        
        try:
            import cv2
            cap = cv2.VideoCapture(input_path)
            if cap.isOpened():
                fps = cap.get(cv2.CAP_PROP_FPS)
                frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                cap.release()
                return frame_count / fps if fps > 0 else 0
        except:
            pass
        
        return 0
    
    def transcribe_with_queue(
        self, 
        input_path: str, 
        message_queue: queue.Queue
    ) -> None:
        """
        在线程中执行转录，通过队列发送进度（使用字典便于序列化）
        """
        try:
            duration = self.get_audio_duration(input_path)
            message_queue.put(('start', {'duration': duration}))
            
            segments_generator, info = self.model.transcribe(
                input_path,
                beam_size=10,
                best_of=8,
                vad_filter=True,
                word_timestamps=True,
                condition_on_previous_text=False,
                patience=1.0,
                length_penalty=1.0,
            )
            
            # 立即发送语言信息
            message_queue.put(('info', {
                'language': info.language,
                'probability': info.language_probability
            }))
            
            # 逐个片段处理
            all_segments = []
            for segment in segments_generator:
                # 使用字典而不是对象，避免序列化问题
                seg_dict = {
                    'start': float(segment.start),
                    'end': float(segment.end),
                    'text': str(segment.text).strip()
                }
                all_segments.append(seg_dict)
                
                # 发送片段和进度
                message_queue.put(('segment', seg_dict))
                message_queue.put(('progress', {
                    'current': float(segment.end),
                    'total': float(duration),
                    'segments': len(all_segments)
                }))
            
            # 发送完成信号
            message_queue.put(('done', {
                'language': info.language,
                'language_probability': float(info.language_probability),
                'duration': float(duration),
                'segments': all_segments
            }))
            
        except Exception as e:
            message_queue.put(('error', str(e)))

    def generate_srt(self, segments: List[TranscriptionSegment]) -> str:
        def format_time_srt(seconds):
            hours = int(seconds // 3600)
            minutes = int((seconds % 3600) // 60)
            secs = int(seconds % 60)
            millis = int((seconds % 1) * 1000)
            return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"
        
        lines = []
        for i, seg in enumerate(segments, 1):
            lines.extend([
                str(i),
                f"{format_time_srt(seg.start)} --> {format_time_srt(seg.end)}",
                seg.text,
                ""
            ])
        return "\n".join(lines)

    def generate_ass(self, segments: List[TranscriptionSegment]) -> str:
        def format_time_ass(seconds):
            hours = int(seconds // 3600)
            minutes = int((seconds % 3600) // 60)
            secs = int(seconds % 60)
            cents = int((seconds % 1) * 100)
            return f"{hours}:{minutes:02d}:{secs:02d}.{cents:02d}"
        
        header = """[Script Info]
Title: Auto-generated Subtitles
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,48,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,2,0,2,20,20,30,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
        
        lines = [header]
        for seg in segments:
            text = seg.text.replace('\\', '\\\\').replace('\n', '\\N')
            lines.append(f"Dialogue: 0,{format_time_ass(seg.start)},{format_time_ass(seg.end)},Default,,0,0,0,,{text}")
        
        return "\n".join(lines)

    def generate_lrc(self, segments: List[TranscriptionSegment]) -> str:
        lines = []
        for seg in segments:
            minutes = int(seg.start // 60)
            seconds = int(seg.start % 60)
            millis = int((seg.start % 1) * 100)
            lines.append(f"[{minutes:02d}:{seconds:02d}.{millis:02d}] {seg.text}")
        return "\n".join(lines)

    def generate_txt(self, segments: List[TranscriptionSegment]) -> str:
        return "\n".join(seg.text for seg in segments)