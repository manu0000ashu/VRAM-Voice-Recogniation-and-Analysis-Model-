import os
import numpy as np
import librosa
from scipy.signal import find_peaks
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import pickle
from typing import List, Tuple, Dict, Any

class AudioProcessor:
    """
    Handles audio processing, feature extraction, and vector quantization for HMM.
    """
    def __init__(self, n_mfcc: int = 13, n_fft: int = 512, hop_length: int = 256, 
                 n_clusters: int = 64, sample_rate: int = 16000):
        """
        Initialize the audio processor.
        
        Args:
            n_mfcc: Number of MFCC coefficients to extract
            n_fft: Size of FFT window
            hop_length: Number of samples between successive frames
            n_clusters: Number of clusters for vector quantization
            sample_rate: Target sample rate for audio files
        """
        self.n_mfcc = n_mfcc
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_clusters = n_clusters
        self.sample_rate = sample_rate
        self.scaler = StandardScaler()
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        self.is_fitted = False

    def _detect_speech_segments(self, y: np.ndarray, sr: int, frame_length: int = 2048, hop_length: int = 512, 
                              threshold: float = 0.03, min_silence_dur: float = 0.1) -> List[Dict[str, float]]:
        """
        Detect speech segments using energy thresholding.
        
        Args:
            y: Audio time series
            sr: Sample rate
            frame_length: FFT window size
            hop_length: Number of samples between frames
            threshold: Energy threshold for speech detection
            min_silence_dur: Minimum duration of silence to split segments (seconds)
            
        Returns:
            List of dicts with 'start' and 'end' times of speech segments
        """
        # Calculate frame energy
        energy = np.array([
            np.sum(np.abs(y[i:i+frame_length]**2))
            for i in range(0, len(y), hop_length)
        ])
        
        # Normalize energy
        energy = (energy - np.min(energy)) / (np.max(energy) - np.min(energy) + 1e-10)
        
        # Find speech segments
        speech_frames = energy > threshold
        speech_samples = np.repeat(speech_frames, hop_length)[:len(y)]
        
        # Convert to time segments
        segments = []
        is_speech = False
        start_idx = 0
        
        for i, sample in enumerate(speech_samples):
            if sample and not is_speech:
                start_idx = i
                is_speech = True
            elif not sample and is_speech:
                segments.append({
                    'start': start_idx / sr,
                    'end': i / sr,
                    'duration': (i - start_idx) / sr
                })
                is_speech = False
        
        # Handle case where audio ends during speech
        if is_speech:
            segments.append({
                'start': start_idx / sr,
                'end': len(y) / sr,
                'duration': (len(y) - start_idx) / sr
            })
            
        return segments
    
    def _calculate_speaking_rate(self, segments: List[Dict[str, float]], audio_duration: float) -> Dict[str, float]:
        """
        Calculate speaking rate statistics.
        
        Args:
            segments: List of speech segments
            audio_duration: Total duration of the audio in seconds
            
        Returns:
            Dictionary with speaking rate statistics
        """
        if not segments:
            return {
                'speech_duration': 0.0,
                'speaking_rate': 0.0,
                'speech_ratio': 0.0,
                'avg_segment_duration': 0.0,
                'n_segments': 0
            }
            
        speech_duration = sum(seg['duration'] for seg in segments)
        n_segments = len(segments)
        
        return {
            'speech_duration': speech_duration,
            'speaking_rate': n_segments / (speech_duration + 1e-10),  # segments per second
            'speech_ratio': speech_duration / (audio_duration + 1e-10),  # ratio of speech to total duration
            'avg_segment_duration': speech_duration / n_segments if n_segments > 0 else 0,
            'n_segments': n_segments
        }
    
    def _extract_temporal_features(self, y: np.ndarray, sr: int) -> Dict[str, float]:
        """
        Extract temporal features from audio.
        
        Args:
            y: Audio time series
            sr: Sample rate
            
        Returns:
            Dictionary of temporal features
        """
        # Detect speech segments
        segments = self._detect_speech_segments(y, sr)
        
        # Calculate speaking rate statistics
        audio_duration = len(y) / sr
        rate_stats = self._calculate_speaking_rate(segments, audio_duration)
        
        # Calculate rhythm features (peak intervals)
        if len(segments) > 1:
            segment_starts = [seg['start'] for seg in segments]
            intervals = np.diff(segment_starts)
            rhythm_stats = {
                'interval_mean': float(np.mean(intervals)),
                'interval_std': float(np.std(intervals)),
                'interval_min': float(np.min(intervals)),
                'interval_max': float(np.max(intervals))
            }
        else:
            rhythm_stats = {
                'interval_mean': 0.0,
                'interval_std': 0.0,
                'interval_min': 0.0,
                'interval_max': 0.0
            }
        
        # Combine all features
        temporal_features = {**rate_stats, **rhythm_stats}
        
        return temporal_features

    def extract_features(self, audio_path: str, return_temporal: bool = False) -> np.ndarray:
        """
        Extract MFCC, delta, and delta-delta features from an audio file.
        
        Args:
            audio_path: Path to the audio file
            return_temporal: If True, returns a tuple of (features, temporal_features)
            
        Returns:
            numpy.ndarray: Feature matrix of shape (n_features, n_frames)
            or tuple of (features, temporal_features) if return_temporal is True
        """
        # Load audio file
        y, sr = librosa.load(audio_path, sr=self.sample_rate)
        
        # Extract MFCCs
        mfccs = librosa.feature.mfcc(
            y=y, 
            sr=sr, 
            n_mfcc=self.n_mfcc,
            n_fft=self.n_fft,
            hop_length=self.hop_length
        )
        
        # Calculate delta and delta-delta features
        delta = librosa.feature.delta(mfccs)
        delta2 = librosa.feature.delta(mfccs, order=2)
        
        # Stack features vertically
        features = np.vstack([mfccs, delta, delta2])  # Shape: (39, n_frames)
        
        if return_temporal:
            # Extract temporal features
            temporal_features = self._extract_temporal_features(y, sr)
            return features, temporal_features
            
        return features

    def fit(self, audio_paths: List[str]):
        """
        Fit the scaler and k-means model on a set of training audio files.
        
        Args:
            audio_paths: List of paths to audio files for training
        """
        all_features = []
        
        # Extract features from all training files
        for path in audio_paths:
            features = self.extract_features(path)
            all_features.append(features.T)  # Transpose for sklearn
        
        # Stack all features and fit scaler
        X = np.vstack(all_features)  # Shape: (n_total_frames, 39)
        X_scaled = self.scaler.fit_transform(X)
        
        # Fit k-means on scaled features
        self.kmeans.fit(X_scaled)
        self.is_fitted = True
        
        return self

    def audio_to_observations(self, audio_path: str, return_temporal: bool = False) -> np.ndarray:
        """
        Convert an audio file to a sequence of observation symbols.
        
        Args:
            audio_path: Path to the audio file
            return_temporal: If True, returns a tuple of (observations, temporal_features)
            
        Returns:
            numpy.ndarray: Array of observation indices
            or tuple of (observations, temporal_features) if return_temporal is True
        """
        if not self.is_fitted:
            raise RuntimeError("Processor must be fitted on training data first")
        
        # Extract features with temporal analysis
        if return_temporal:
            features, temporal_features = self.extract_features(audio_path, return_temporal=True)
        else:
            features = self.extract_features(audio_path, return_temporal=False)
        
        # Transpose for sklearn (n_samples, n_features)
        features = features.T
        
        # Scale features
        features_scaled = self.scaler.transform(features)
        
        # Convert to observation symbols
        observations = self.kmeans.predict(features_scaled)
        
        if return_temporal:
            return observations, temporal_features
            
        return observations
    
    def save(self, path: str):
        """Save the processor to a file."""
        with open(path, 'wb') as f:
            pickle.dump(self, f)
    
    @classmethod
    def load(cls, path: str) -> 'AudioProcessor':
        """Load a processor from a file."""
        with open(path, 'rb') as f:
            return pickle.load(f)
    
    def visualize_features(self, audio_path: str, output_path: str = None):
        """
        Visualize MFCC features for an audio file.
        
        Args:
            audio_path: Path to the audio file
            output_path: Optional path to save the plot. If None, displays the plot.
        """
        import matplotlib.pyplot as plt
        
        # Extract features
        features = self.extract_features(audio_path)
        
        # Create figure
        plt.figure(figsize=(12, 10))
        
        # Plot waveform
        plt.subplot(4, 1, 1)
        y, sr = librosa.load(audio_path, sr=self.sample_rate)
        librosa.display.waveshow(y, sr=sr)
        plt.title('Waveform')
        
        # Plot MFCCs
        plt.subplot(4, 1, 2)
        librosa.display.specshow(features[:13], 
                               sr=sr, 
                               hop_length=self.hop_length,
                               x_axis='time',
                               y_axis='mel')
        plt.colorbar(format='%+2.0f dB')
        plt.title('MFCCs (0-12)')
        
        # Plot Deltas
        plt.subplot(4, 1, 3)
        librosa.display.specshow(features[13:26], 
                               sr=sr, 
                               hop_length=self.hop_length,
                               x_axis='time',
                               y_axis='mel')
        plt.colorbar(format='%+2.0f dB')
        plt.title('Delta MFCCs')
        
        # Plot Delta-Deltas
        plt.subplot(4, 1, 4)
        img = librosa.display.specshow(features[26:], 
                                     sr=sr, 
                                     hop_length=self.hop_length,
                                     x_axis='time',
                                     y_axis='mel')
        plt.colorbar(format='%+2.0f dB')
        plt.title('Delta-Delta MFCCs')
        
        plt.tight_layout()
        if output_path:
            plt.savefig(output_path)
            print(f"Saved visualization to {output_path}")
        else:
            plt.show()

def process_audio_directory(directory: str, processor: AudioProcessor = None, 
                          n_clusters: int = 64, include_temporal: bool = False) -> Tuple[AudioProcessor, dict]:
    """
    Process all audio files in a directory and return observation sequences.
    
    Args:
        directory: Directory containing audio files
        processor: Optional pre-initialized AudioProcessor
        n_clusters: Number of clusters for vector quantization
        
    Returns:
        Tuple of (fitted AudioProcessor, dict of {filename: observations})
    """
    # Get all audio files in directory
    audio_files = [os.path.join(directory, f) for f in os.listdir(directory) 
                  if f.lower().endswith(('.wav', '.mp3', '.flac', '.ogg'))]
    
    if not audio_files:
        raise ValueError(f"No audio files found in {directory}")
    
    # Initialize processor if not provided
    if processor is None:
        processor = AudioProcessor(n_clusters=n_clusters)
    
    # Fit processor on all audio files
    processor.fit(audio_files)
    
    # Convert all audio files to observation sequences
    observations = {}
    for audio_file in audio_files:
        obs = processor.audio_to_observations(audio_file)
        observations[os.path.basename(audio_file)] = obs
    
    return processor, observations
