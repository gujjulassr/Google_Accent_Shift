#!/usr/bin/env python3
"""
Script to check data loader and identify problematic files
"""

import os
import sys
import torch
import numpy as np
from pathlib import Path

# Add the current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_utils import TextAudioSpeakerLoader, TextAudioSpeakerCollate
from utils.model import rand_slice_segments, slice_segments

def check_audio_file(audio_path):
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
        
        return True, f"Duration: {duration:.3f}s, Max amplitude: {np.max(np.abs(audio)):.6f}"
        
    except Exception as e:
        return False, f"Error loading file: {str(e)}"

def check_spec_file(spec_path):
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

def test_rand_slice_segments(x, x_lengths, segment_size=32):
    """Test the rand_slice_segments function with given data"""
    try:
        print(f"Testing with x shape: {x.shape}, x_lengths: {x_lengths}")
        print(f"x_lengths type: {type(x_lengths)}, x_lengths shape: {x_lengths.shape if hasattr(x_lengths, 'shape') else 'scalar'}")
        
        # Test the function
        ret, ids_str = rand_slice_segments(x, x_lengths, segment_size)
        print(f"✅ Success! Output shape: {ret.shape}")
        return True, "Success"
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        return False, str(e)

def check_dataset(config_path, max_samples=100):
    """Check the dataset for problematic files"""
    print(f"Checking dataset with config: {config_path}")
    
    # Load config
    import yaml
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Create data loader
    train_dataset = TextAudioSpeakerLoader(
        config['data']['training_files'],
        config['data']
    )
    
    print(f"Dataset size: {len(train_dataset)}")
    
    # Check first few samples
    problematic_files = []
    short_files = []
    
    for i in range(min(max_samples, len(train_dataset))):
        try:
            # Get sample
            text, spec, wav, sid = train_dataset[i]
            
            # Get file path
            file_info = train_dataset.audiopaths_sid_text[i]
            audio_path = file_info[0]
            
            print(f"\n--- Sample {i+1}/{max_samples} ---")
            print(f"File: {os.path.basename(audio_path)}")
            print(f"Text length: {len(text)}")
            print(f"Spec shape: {spec.shape}")
            print(f"Wav shape: {wav.shape}")
            print(f"Speaker ID: {sid}")
            
            # Check if spec is too short
            if spec.shape[1] < 32:
                short_files.append((audio_path, spec.shape[1]))
                print(f"⚠️  WARNING: Spec too short ({spec.shape[1]} < 32)")
            
            # Test rand_slice_segments
            # Create a batch-like tensor
            x = spec.unsqueeze(0)  # Add batch dimension
            x_lengths = torch.tensor([spec.shape[1]])
            
            success, msg = test_rand_slice_segments(x, x_lengths, segment_size=32)
            if not success:
                problematic_files.append((audio_path, msg))
            
        except Exception as e:
            print(f"❌ Error processing sample {i}: {str(e)}")
            problematic_files.append((train_dataset.audiopaths_sid_text[i][0], str(e)))
    
    # Summary
    print(f"\n{'='*50}")
    print(f"SUMMARY:")
    print(f"Total samples checked: {max_samples}")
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

def check_batch_processing(config_path, batch_size=4):
    """Check batch processing with collate function"""
    print(f"\n{'='*50}")
    print(f"Testing batch processing...")
    
    # Load config
    import yaml
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Create data loader
    train_dataset = TextAudioSpeakerLoader(
        config['data']['training_files'],
        config['data']
    )
    
    # Create collate function
    collate_fn = TextAudioSpeakerCollate()
    
    # Create a small batch
    batch_indices = list(range(min(batch_size, len(train_dataset))))
    batch_data = [train_dataset[i] for i in batch_indices]
    
    try:
        # Collate the batch
        text_padded, text_lengths, spec_padded, spec_lengths, wav_padded, wav_lengths, sid = collate_fn(batch_data)
        
        print(f"✅ Batch collation successful!")
        print(f"Text padded shape: {text_padded.shape}")
        print(f"Spec padded shape: {spec_padded.shape}")
        print(f"Wav padded shape: {wav_padded.shape}")
        print(f"Text lengths: {text_lengths}")
        print(f"Spec lengths: {spec_lengths}")
        print(f"Wav lengths: {wav_lengths}")
        
        # Test rand_slice_segments with batch data
        print(f"\nTesting rand_slice_segments with batch data...")
        success, msg = test_rand_slice_segments(spec_padded, spec_lengths, segment_size=32)
        
        if success:
            print(f"✅ Batch processing successful!")
        else:
            print(f"❌ Batch processing failed: {msg}")
            
    except Exception as e:
        print(f"❌ Error in batch processing: {str(e)}")

if __name__ == "__main__":
    # Check different config files
    config_files = [
        "datasets/vctk_base/config.yaml",
        # "datasets/ljs_base/config.yaml",
        # "datasets/madasr23_base/config.yaml"
    ]
    
    for config_file in config_files:
        if os.path.exists(config_file):
            print(f"\n{'='*60}")
            print(f"Checking config: {config_file}")
            print(f"{'='*60}")
            
            try:
                problematic, short = check_dataset(config_file, max_samples=50)
                check_batch_processing(config_file, batch_size=4)
            except Exception as e:
                print(f"❌ Error checking {config_file}: {str(e)}")
        else:
            print(f"Config file not found: {config_file}")
    
    print(f"\n{'='*60}")
    print(f"Data loader check completed!")
    print(f"{'='*60}") 