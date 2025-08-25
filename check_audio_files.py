#!/usr/bin/env python3
"""
Simple script to check audio files in the dataset for issues
"""

import os
import sys
import torch
import numpy as np
from pathlib import Path

# Add the current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def check_audio_file_direct(audio_path):
    """Check if an audio file is valid and get its properties"""
    try:
        import librosa
        # Load audio file
        audio, sr = librosa.load(audio_path, sr=None)
        
        # Check if audio is empty or too short
        if len(audio) == 0:
            return False, "Empty audio file"
        
        # Check duration
        duration = len(audio) / sr
        if duration < 0.1:  # Less than 100ms
            return False, f"Audio too short: {duration:.3f}s"
        
        # Check for silence
        if np.max(np.abs(audio)) < 1e-6:
            return False, "Silent audio file"
        
        # Calculate number of frames (assuming hop_length=256)
        hop_length = 256
        num_frames = int(len(audio) / hop_length)
        
        return True, f"Duration: {duration:.3f}s, Frames: {num_frames}, Max amplitude: {np.max(np.abs(audio)):.6f}"
        
    except Exception as e:
        return False, f"Error loading file: {str(e)}"

def check_spec_file_direct(spec_path):
    """Check if a spectrogram file is valid"""
    try:
        spec = torch.load(spec_path)
        
        # Check if spec is empty
        if spec.numel() == 0:
            return False, "Empty spectrogram"
        
        # Check dimensions
        if len(spec.shape) != 2:
            return False, f"Invalid spec shape: {spec.shape}"
        
        # Check for NaN or inf values
        if torch.isnan(spec).any() or torch.isinf(spec).any():
            return False, "Contains NaN or inf values"
        
        # Check if spec is too short
        if spec.shape[1] < 32:  # segment_size
            return False, f"Spec too short: {spec.shape[1]} frames"
        
        return True, f"Shape: {spec.shape}, Min: {spec.min():.6f}, Max: {spec.max():.6f}"
        
    except Exception as e:
        return False, f"Error loading spec: {str(e)}"

def iterate_dataset_files(filelist_path, max_files=100):
    """Iterate through dataset files and check for issues"""
    print(f"Checking files from: {filelist_path}")
    
    if not os.path.exists(filelist_path):
        print(f"❌ File not found: {filelist_path}")
        return
    
    problematic_files = []
    short_files = []
    total_files = 0
    
    with open(filelist_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    print(f"Total files in list: {len(lines)}")
    
    for i, line in enumerate(lines[:max_files]):
        line = line.strip()
        if not line:
            continue
            
        # Parse the line (format: audio_path|speaker_id|text)
        parts = line.split('|')
        if len(parts) < 3:
            print(f"⚠️  Invalid line format: {line}")
            continue
            
        audio_path = parts[0].strip()
        speaker_id = parts[1].strip()
        text = parts[2].strip()
        
        total_files += 1
        
        print(f"\n--- File {total_files}/{min(max_files, len(lines))} ---")
        print(f"Audio: {os.path.basename(audio_path)}")
        print(f"Speaker: {speaker_id}")
        print(f"Text length: {len(text.split())}")
        
        # Check if audio file exists
        if not os.path.exists(audio_path):
            print(f"❌ Audio file not found: {audio_path}")
            problematic_files.append((audio_path, "File not found"))
            continue
        
        # Check audio file
        audio_ok, audio_msg = check_audio_file_direct(audio_path)
        if not audio_ok:
            print(f"❌ Audio file issue: {audio_msg}")
            problematic_files.append((audio_path, audio_msg))
        else:
            print(f"✅ Audio: {audio_msg}")
        
        # Check spectrogram file
        spec_path = audio_path.replace('.wav', '.spec.pt')
        if os.path.exists(spec_path):
            spec_ok, spec_msg = check_spec_file_direct(spec_path)
            if not spec_ok:
                print(f"❌ Spec file issue: {spec_msg}")
                problematic_files.append((audio_path, f"Spec: {spec_msg}"))
            else:
                print(f"✅ Spec: {spec_msg}")
                
                # Check if spec is too short
                try:
                    spec = torch.load(spec_path)
                    if spec.shape[1] < 32:
                        short_files.append((audio_path, spec.shape[1]))
                        print(f"⚠️  WARNING: Spec too short ({spec.shape[1]} < 32)")
                except:
                    pass
        else:
            print(f"⚠️  Spec file not found: {spec_path}")
    
    # Summary
    print(f"\n{'='*50}")
    print(f"SUMMARY:")
    print(f"Total files checked: {total_files}")
    print(f"Problematic files: {len(problematic_files)}")
    print(f"Short files (< 32 frames): {len(short_files)}")
    
    if problematic_files:
        print(f"\nProblematic files:")
        for file_path, error in problematic_files:
            print(f"  {os.path.basename(file_path)}: {error}")
    
    if short_files:
        print(f"\nShort files:")
        for file_path, length in short_files:
            print(f"  {os.path.basename(file_path)}: {length} frames")
    
    return problematic_files, short_files

def main():
    """Main function to check different dataset files"""
    
    # Common filelist paths
    filelist_paths = [
        "Data/gujarati_audio_sid_text_train.txt",
        "Data/gujarati_audio_sid_text_val.txt",
        "Data/gujarati_audio_sid_text_test.txt",
        "datasets/vctk_base/filelists/vctk_audio_sid_text_train.txt",
        "datasets/vctk_base/filelists/vctk_audio_sid_text_val.txt",
        "datasets/ljs_base/filelists/ljs_audio_text_train.txt",
        "datasets/ljs_base/filelists/ljs_audio_text_val.txt",
    ]
    
    for filelist_path in filelist_paths:
        if os.path.exists(filelist_path):
            print(f"\n{'='*60}")
            print(f"Checking filelist: {filelist_path}")
            print(f"{'='*60}")
            
            try:
                problematic, short = iterate_dataset_files(filelist_path, max_files=50)
            except Exception as e:
                print(f"❌ Error checking {filelist_path}: {str(e)}")
        else:
            print(f"Filelist not found: {filelist_path}")
    
    print(f"\n{'='*60}")
    print(f"Audio file check completed!")
    print(f"{'='*60}")

if __name__ == "__main__":
    main() 