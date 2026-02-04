#!/usr/bin/env python3
"""
Speaker Verification Test Script
--------------------------------
This script compares two audio files to determine if they're from the same speaker.

USAGE:
1. Edit the AUDIO_FILE_1 and AUDIO_FILE_2 paths below
2. Run: python test_verification.py
"""
# Add these imports at the top of the file
import warnings
import os
os.environ['LOKY_MAX_CPU_COUNT'] = '1'  # Suppress the CPU core warning

# Suppress specific warnings
warnings.filterwarnings("ignore", category=UserWarning, module="joblib")
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
warnings.filterwarnings("ignore", category=RuntimeWarning)

# Add this function to suppress HMM convergence messages
def suppress_hmm_warnings():
    import logging
    logging.getLogger('hmmlearn').setLevel(logging.ERROR)

suppress_hmm_warnings()
import argparse
import sys
from speaker_verifier import SpeakerVerifier

# ===== CONFIGURATION =====
# Replace these paths with your audio file paths
AUDIO_FILE_1 = "/Users/ashirwadbhardwaj/VCAS/data/fluent_speech_commands/fluent_speech_commands_dataset/wavs/speakers/5BEzPgPKe8taG9OB/6169d310-457b-11e9-9600-8f19ade2128c.wav"
AUDIO_FILE_2 = "/Users/ashirwadbhardwaj/VCAS/data/fluent_speech_commands/fluent_speech_commands_dataset/wavs/speakers/5o9BvRGEGvhaeBwA/41944bd0-44e8-11e9-a1ea-79ca03012c0e.wav"
THRESHOLD = -2016.23  # Adjust this if needed (lower = more strict)
# =========================

def check_file(path):
    """Check if file exists and is readable."""
    if not os.path.exists(path):
        print(f"❌ Error: File not found: {path}")
        return False
    if not os.access(path, os.R_OK):
        print(f"❌ Error: Cannot read file (permission denied): {path}")
        return False
    return True

def main():
    print("\n" + "="*50)
    print("  SPEAKER VERIFICATION TEST".center(50))
    print("="*50)
    
    # Check files
    if not all(check_file(f) for f in [AUDIO_FILE_1, AUDIO_FILE_2]):
        sys.exit(1)
    
    print("\n🔍 Comparing audio files:")
    print(f"1. {os.path.basename(AUDIO_FILE_1)}")
    print(f"2. {os.path.basename(AUDIO_FILE_2)}")
    print(f"\nThreshold: {THRESHOLD} (lower = more strict)")

    # Initialize verifier
    try:
        verifier = SpeakerVerifier()
        print("\n🚀 Initialized speaker verifier...")
    except Exception as e:
        print(f"\n❌ Failed to initialize verifier: {str(e)}")
        sys.exit(1)

    # Enroll a new speaker
    speaker_id = "test_speaker"
    audio_paths = [AUDIO_FILE_1, AUDIO_FILE_2]
    try:
        print(f"\n🔊 Enrolling speaker '{speaker_id}' with {len(audio_paths)} audio files...")
        verifier.enroll_speaker(speaker_id, audio_paths, n_states=5, n_iter=10)
        print("✅ Speaker enrolled successfully!")
    except Exception as e:
        print(f"❌ Error enrolling speaker: {str(e)}")
        sys.exit(1)

    # Compare audio files
    try:
        print("🔊 Processing audio files (this may take a moment)...")
        result = verifier.compare_two_audios(AUDIO_FILE_1, AUDIO_FILE_2, THRESHOLD)
        
        print("\n" + "="*50)
        print("  VERIFICATION RESULTS".center(50))
        print("="*50)
        print(f"\n📊 Similarity Score: {result['similarity_score']:.2f}")
        print(f"   (Lower scores indicate more similar voices)")
        
        if result['is_same_speaker']:
            print("\n✅ VERDICT: SAME SPEAKER")
        else:
            print("\n❌ VERDICT: DIFFERENT SPEAKERS")
            
        print("\n" + "="*50)
        
    except Exception as e:
        print(f"\n❌ Error during verification: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()