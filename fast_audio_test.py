import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
import librosa
import warnings
import time
warnings.filterwarnings('ignore')

class FastAudioTest:
    """Fast test for two audio files with progress"""
    
    def __init__(self, sample_rate=16000, embedding_dim=256):
        self.sample_rate = sample_rate
        self.embedding_dim = embedding_dim
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load the trained model architecture
        class TestNetwork(nn.Module):
            def __init__(self, input_dim=52, embedding_dim=256):
                super(TestNetwork, self).__init__()
                
                self.shared_network = nn.Sequential(
                    nn.Linear(input_dim, 512),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    
                    nn.Linear(512, 256),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    
                    nn.Linear(256, embedding_dim),
                )
                
            def forward(self, x):
                embedding = self.shared_network(x)
                return F.normalize(embedding, p=2, dim=1)
        
        self.network = TestNetwork(embedding_dim=embedding_dim).to(self.device)
        self.scaler = StandardScaler()
        self.speaker_embeddings = {}
        self.is_trained = False
        
        # Load the trained model
        self.load_model()
    
    def load_model(self):
        """Load the trained 85.35% model"""
        print("🔄 Loading model...")
        start_time = time.time()
        
        model_path = 'targeted_70_model.pkl'
        
        if not os.path.exists(model_path):
            print(f"❌ Model file not found: {model_path}")
            return False
        
        try:
            import pickle
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
            
            self.network.load_state_dict(model_data['network'])
            self.scaler = model_data['scaler']
            self.speaker_embeddings = model_data['speaker_embeddings']
            self.is_trained = model_data['is_trained']
            
            load_time = time.time() - start_time
            print(f"✅ Model loaded successfully in {load_time:.2f} seconds!")
            return True
            
        except Exception as e:
            print(f"❌ Error loading model: {str(e)}")
            return False
    
    def extract_features(self, audio_path):
        """Extract features with progress"""
        try:
            print(f"📊 Loading audio: {os.path.basename(audio_path)}")
            start_time = time.time()
            
            y, sr = librosa.load(audio_path, sr=self.sample_rate)
            y, _ = librosa.effects.trim(y, top_db=20)
            y = librosa.util.normalize(y)
            
            load_time = time.time() - start_time
            print(f"   ✅ Audio loaded in {load_time:.2f}s")
            
            print("   📈 Extracting MFCC features...")
            start_time = time.time()
            
            # Extract MFCC (13 coefficients)
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
            delta_mfcc = librosa.feature.delta(mfcc)
            
            # Combine and take statistics
            features = np.concatenate([mfcc, delta_mfcc], axis=0)
            
            # Take mean and std as fixed-length representation
            feat_mean = np.mean(features, axis=1)
            feat_std = np.std(features, axis=1)
            
            extract_time = time.time() - start_time
            print(f"   ✅ Features extracted in {extract_time:.2f}s")
            
            return np.concatenate([feat_mean, feat_std])
            
        except Exception as e:
            print(f"❌ Error extracting features from {audio_path}: {str(e)}")
            return None
    
    def compare_two_audios(self, audio_path1, audio_path2):
        """Compare two audio files with progress"""
        if not self.is_trained:
            return None
        
        print(f"\n🔄 Comparing audio files...")
        print(f"🎵 File 1: {os.path.basename(audio_path1)}")
        print(f"🎵 File 2: {os.path.basename(audio_path2)}")
        
        # Check if files exist
        if not os.path.exists(audio_path1):
            print(f"❌ Audio file 1 not found: {audio_path1}")
            return None
        
        if not os.path.exists(audio_path2):
            print(f"❌ Audio file 2 not found: {audio_path2}")
            return None
        
        # Extract features for both files
        feat1 = self.extract_features(audio_path1)
        if feat1 is None:
            return None
            
        feat2 = self.extract_features(audio_path2)
        if feat2 is None:
            return None
        
        print("🔍 Computing similarity...")
        start_time = time.time()
        
        # Normalize features
        feat1 = self.scaler.transform([feat1])[0]
        feat2 = self.scaler.transform([feat2])[0]
        
        # Get embeddings
        self.network.eval()
        with torch.no_grad():
            emb1 = self.network(torch.FloatTensor(feat1).unsqueeze(0).to(self.device))
            emb2 = self.network(torch.FloatTensor(feat2).unsqueeze(0).to(self.device))
        
        # Calculate similarity
        cosine_sim = cosine_similarity(emb1.cpu().numpy(), emb2.cpu().numpy())[0][0]
        euclidean_dist = np.linalg.norm(emb1.cpu().numpy() - emb2.cpu().numpy())
        
        # Make prediction
        threshold = 0.52
        is_same_speaker = cosine_sim >= threshold
        
        # Confidence score
        confidence = abs(cosine_sim - threshold) / threshold * 100
        confidence = min(confidence, 100)
        
        compute_time = time.time() - start_time
        print(f"   ✅ Similarity computed in {compute_time:.2f}s")
        
        return {
            'similarity_score': float(cosine_sim),
            'euclidean_distance': float(euclidean_dist),
            'threshold_used': threshold,
            'is_same_speaker': bool(is_same_speaker),
            'confidence': float(confidence),
            'prediction': 'SAME SPEAKER' if is_same_speaker else 'DIFFERENT SPEAKERS'
        }

def main():
    """Main function with direct file input"""
    print("🎤 FAST SPEAKER VERIFICATION TEST")
    print("="*50)
    
    # Initialize tester
    tester = FastAudioTest()
    
    if not tester.is_trained:
        print("❌ Failed to load model")
        return
    
    print("✅ Model ready!")
    
    # Direct file inputs (hardcoded for speed)
    audio1 = "/Users/ashirwadbhardwaj/VCAS/HMM/audio input /WhatsApp Audio 2026-01-31 at 13.23.04.wav"
    audio2 = "/Users/ashirwadbhardwaj/VCAS/HMM/audio input /WhatsApp Audio 2026-01-31 at 13.23.10.wav"
    
    print(f"\n📁 Testing files:")
    print(f"🎵 File 1: {os.path.basename(audio1)}")
    print(f"🎵 File 2: {os.path.basename(audio2)}")
    
    # Compare the files
    start_time = time.time()
    result = tester.compare_two_audios(audio1, audio2)
    total_time = time.time() - start_time
    
    if result is None:
        print("❌ Test failed")
        return
    
    # Display results
    print("\n" + "="*60)
    print("🔍 RESULTS")
    print("="*60)
    print(f"📊 Similarity Score: {result['similarity_score']:.4f}")
    print(f"📏 Euclidean Distance: {result['euclidean_distance']:.4f}")
    print(f"🎯 Threshold: {result['threshold_used']}")
    print(f"💯 Confidence: {result['confidence']:.1f}%")
    print(f"⏱️  Total Time: {total_time:.2f} seconds")
    
    # Prediction
    prediction = result['prediction']
    if 'SAME' in prediction:
        print(f"\n🎉 PREDICTION: {prediction}")
        print("✅ The audio files are likely from the SAME speaker")
    else:
        print(f"\n🚫 PREDICTION: {prediction}")
        print("❌ The audio files are likely from DIFFERENT speakers")
    
    # Analysis
    print(f"\n📈 Analysis:")
    if result['similarity_score'] >= 0.8:
        print("   ✅ Very strong match - characteristics are nearly identical")
    elif result['similarity_score'] >= 0.6:
        print("   ✅ Strong match - many characteristics align")
    elif result['similarity_score'] >= 0.52:
        print("   ⚠️  Moderate match - some characteristics align")
    elif result['similarity_score'] >= 0.4:
        print("   ❌ Weak match - few characteristics align")
    else:
        print("   ❌ No match - characteristics are very different")
    
    print("="*60)

if __name__ == "__main__":
    main()
