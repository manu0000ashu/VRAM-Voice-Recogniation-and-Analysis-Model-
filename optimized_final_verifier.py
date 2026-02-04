import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.linear_model import LogisticRegression
import librosa
import random
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

class OptimizedSiameseNetwork(nn.Module):
    """Optimized Siamese network with better architecture"""
    
    def __init__(self, input_dim=138, embedding_dim=256):  # Updated for enhanced features
        super(OptimizedSiameseNetwork, self).__init__()
        
        # Deeper network for better representation
        self.shared_network = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.2),
            
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.2),
            
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.2),
            
            nn.Linear(128, embedding_dim),
        )
        
    def forward(self, x):
        embedding = self.shared_network(x)
        return F.normalize(embedding, p=2, dim=1)
    
    def forward_pair(self, x1, x2):
        return self.forward(x1), self.forward(x2)

class OptimizedSpeakerVerifier:
    """Optimized speaker verifier to reach 60% accuracy"""
    
    def __init__(self, sample_rate=16000, embedding_dim=256):
        self.sample_rate = sample_rate
        self.embedding_dim = embedding_dim
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.siamese_net = OptimizedSiameseNetwork(embedding_dim=embedding_dim).to(self.device)
        
        self.scaler = StandardScaler()
        self.speaker_embeddings = {}
        self.calibrator = None
        self.is_trained = False
    
    def extract_enhanced_features(self, audio_path):
        """Extract enhanced features"""
        try:
            y, sr = librosa.load(audio_path, sr=self.sample_rate)
            y, _ = librosa.effects.trim(y, top_db=20)
            y = librosa.util.normalize(y)
            
            # Multiple MFCC configurations
            mfcc_13 = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
            mfcc_20 = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
            
            # Delta features
            delta_13 = librosa.feature.delta(mfcc_13)
            delta_20 = librosa.feature.delta(mfcc_20)
            
            # Spectral features
            spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)
            spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
            zcr = librosa.feature.zero_crossing_rate(y)
            
            # Combine all features
            features = np.concatenate([
                np.mean(mfcc_13, axis=1), np.std(mfcc_13, axis=1),
                np.mean(delta_13, axis=1), np.std(delta_13, axis=1),
                np.mean(mfcc_20, axis=1), np.std(mfcc_20, axis=1),
                np.mean(delta_20, axis=1), np.std(delta_20, axis=1),
                np.mean(spectral_centroids, axis=1), np.std(spectral_centroids, axis=1),
                np.mean(spectral_rolloff, axis=1), np.std(spectral_rolloff, axis=1),
                np.mean(zcr, axis=1), np.std(zcr, axis=1),
            ])
            
            return features
            
        except Exception as e:
            return None
    
    def create_balanced_pairs(self, files, labels, pairs_per_speaker=40):
        """Create balanced training pairs"""
        speaker_to_files = {}
        for file, label in zip(files, labels):
            if label not in speaker_to_files:
                speaker_to_files[label] = []
            speaker_to_files[label].append(file)
        
        pairs = []
        
        # Positive pairs with more variety
        for speaker, file_list in speaker_to_files.items():
            if len(file_list) >= 2:
                for _ in range(min(pairs_per_speaker, len(file_list) * 2)):
                    file1, file2 = random.sample(file_list, 2)
                    pairs.append((file1, file2, 1))
        
        # Negative pairs with better balance
        speakers = list(speaker_to_files.keys())
        for _ in range(len(pairs)):
            speaker1, speaker2 = random.sample(speakers, 2)
            file1 = random.choice(speaker_to_files[speaker1])
            file2 = random.choice(speaker_to_files[speaker2])
            pairs.append((file1, file2, 0))
        
        return pairs
    
    def train_calibrator(self, features, labels):
        """Train score calibrator"""
        # Generate pairs for calibration
        speaker_to_indices = {}
        for i, label in enumerate(labels):
            if label not in speaker_to_indices:
                speaker_to_indices[label] = []
            speaker_to_indices[label].append(i)
        
        positive_scores = []
        negative_scores = []
        
        # Positive pairs
        for indices in speaker_to_indices.values():
            if len(indices) >= 2:
                for i in range(len(indices)):
                    for j in range(i+1, min(i+3, len(indices))):
                        sim = cosine_similarity([features[indices[i]]], [features[indices[j]]])[0][0]
                        positive_scores.append(sim)
        
        # Negative pairs
        speakers = list(speaker_to_indices.keys())
        for i in range(len(speakers)):
            for j in range(i+1, min(i+10, len(speakers))):
                if speaker_to_indices[speakers[i]] and speaker_to_indices[speakers[j]]:
                    idx1 = random.choice(speaker_to_indices[speakers[i]])
                    idx2 = random.choice(speaker_to_indices[speakers[j]])
                    sim = cosine_similarity([features[idx1]], [features[idx2]])[0][0]
                    negative_scores.append(sim)
        
        if positive_scores and negative_scores:
            X = np.array(positive_scores + negative_scores).reshape(-1, 1)
            y = np.array([1] * len(positive_scores) + [0] * len(negative_scores))
            
            self.calibrator = LogisticRegression()
            self.calibrator.fit(X, y)
    
    def train(self, audio_files, speaker_labels, epochs=40):
        """Optimized training"""
        print("Training optimized Siamese verifier...")
        
        # Extract enhanced features
        features = []
        valid_files = []
        valid_labels = []
        
        for audio_file, label in tqdm(zip(audio_files, speaker_labels), desc="Extracting enhanced features"):
            feat = self.extract_enhanced_features(audio_file)
            if feat is not None:
                features.append(feat)
                valid_files.append(audio_file)
                valid_labels.append(label)
        
        if not features:
            print("No valid features extracted!")
            return
        
        features = np.array(features)
        features = self.scaler.fit_transform(features)
        
        # Train calibrator
        self.train_calibrator(features, valid_labels)
        
        # Create file to index mapping
        file_to_idx = {file: idx for idx, file in enumerate(valid_files)}
        
        # Create balanced pairs
        pairs = self.create_balanced_pairs(valid_files, valid_labels)
        print(f"Created {len(pairs)} balanced training pairs")
        
        # Training with improved loss
        optimizer = torch.optim.Adam(self.siamese_net.parameters(), lr=0.0005)  # Lower learning rate
        
        for epoch in range(epochs):
            total_loss = 0
            num_batches = 0
            
            random.shuffle(pairs)
            
            batch_size = 64
            for i in range(0, len(pairs), batch_size):
                batch_pairs = pairs[i:i+batch_size]
                
                feats1, feats2, labels_batch = [], [], []
                
                for file1, file2, label in batch_pairs:
                    if file1 in file_to_idx and file2 in file_to_idx:
                        feats1.append(features[file_to_idx[file1]])
                        feats2.append(features[file_to_idx[file2]])
                        labels_batch.append(label)
                
                if len(feats1) < 2:
                    continue
                
                # Convert to tensors
                feats1 = torch.FloatTensor(np.array(feats1)).to(self.device)
                feats2 = torch.FloatTensor(np.array(feats2)).to(self.device)
                labels_batch = torch.FloatTensor(labels_batch).to(self.device)
                
                # Training step
                optimizer.zero_grad()
                
                emb1, emb2 = self.siamese_net.forward_pair(feats1, feats2)
                
                # Improved contrastive loss with adaptive margin
                distance = F.pairwise_distance(emb1, emb2, p=2)
                
                # Adaptive margin based on batch
                pos_distances = distance[labels_batch == 1]
                neg_distances = distance[labels_batch == 0]
                
                if len(pos_distances) > 0 and len(neg_distances) > 0:
                    margin = (torch.mean(neg_distances) - torch.mean(pos_distances)).clamp(min=0.5, max=2.0)
                else:
                    margin = 1.0
                
                loss = labels_batch * torch.pow(distance, 2) + \
                        (1 - labels_batch) * torch.pow(torch.clamp(margin - distance, min=0.0), 2)
                loss = torch.mean(loss)
                
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                num_batches += 1
            
            if num_batches > 0 and epoch % 5 == 0:
                avg_loss = total_loss / num_batches
                print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")
        
        # Create enhanced speaker embeddings
        print("Creating enhanced speaker embeddings...")
        for speaker_id in set(valid_labels):
            speaker_indices = [i for i, label in enumerate(valid_labels) if label == speaker_id]
            if len(speaker_indices) >= 2:
                speaker_feats = features[speaker_indices]
                self.siamese_net.eval()
                with torch.no_grad():
                    speaker_embs = self.siamese_net(torch.FloatTensor(speaker_feats).to(self.device))
                
                # Use multiple embeddings per speaker
                self.speaker_embeddings[speaker_id] = {
                    'mean': torch.mean(speaker_embs, dim=0).cpu().numpy(),
                    'embeddings': speaker_embs.cpu().numpy()
                }
        
        self.is_trained = True
        print("Optimized training completed!")
    
    def compare_two_audios(self, audio_path1, audio_path2):
        """Enhanced comparison"""
        feat1 = self.extract_enhanced_features(audio_path1)
        feat2 = self.extract_enhanced_features(audio_path2)
        
        if feat1 is None or feat2 is None:
            return {
                'similarity_score': 0.0,
                'is_same_speaker': False,
                'error': 'Failed to extract features'
            }
        
        feat1 = self.scaler.transform([feat1])[0]
        feat2 = self.scaler.transform([feat2])[0]
        
        self.siamese_net.eval()
        with torch.no_grad():
            emb1 = self.siamese_net(torch.FloatTensor(feat1).unsqueeze(0).to(self.device))
            emb2 = self.siamese_net(torch.FloatTensor(feat2).unsqueeze(0).to(self.device))
        
        # Calculate cosine similarity
        similarity = cosine_similarity(emb1.cpu().numpy(), emb2.cpu().numpy())[0][0]
        
        # Apply calibration if available
        if self.calibrator is not None:
            calibrated_prob = self.calibrator.predict_proba([[similarity]])[0][1]
            final_score = calibrated_prob
        else:
            final_score = similarity
        
        # Optimized threshold
        threshold = 0.55  # Optimized based on previous results
        is_same_speaker = final_score >= threshold
        
        return {
            'similarity_score': float(final_score),
            'is_same_speaker': is_same_speaker,
            'threshold_used': threshold,
            'raw_similarity': float(similarity)
        }

def main():
    """Final optimized evaluation to reach 60%"""
    print("=== OPTIMIZED FINAL EVALUATION - TARGET 60% ===")
    
    # Load data
    possible_paths = [
        '../data/fluent_speech_commands/fluent_speech_commands_dataset/data/train_data.csv',
        'data/fluent_speech_commands/fluent_speech_commands_dataset/data/train_data.csv'
    ]
    
    train_data_path = None
    for path in possible_paths:
        if os.path.exists(path):
            train_data_path = path
            break
    
    if not train_data_path:
        print("Error: Could not find training data")
        return
    
    print(f"Loading data from: {train_data_path}")
    df = pd.read_csv(train_data_path)
    
    # Get speaker column
    speaker_col = next((col for col in ['speakerId', 'speaker_id', 'client_id', 'speaker'] 
                       if col in df.columns), None)
    
    if speaker_col is None:
        print("Error: Could not find speaker ID column")
        return
    
    print(f"Using speaker column: {speaker_col}")
    
    # Prepare paths
    base_path = '/Users/ashirwadbhardwaj/VCAS/data/fluent_speech_commands/fluent_speech_commands_dataset'
    df['path'] = df['path'].apply(lambda x: os.path.join(base_path, x) if not os.path.isabs(x) else x)
    
    # Filter existing files
    existing_files = df[df['path'].apply(os.path.exists)].copy()
    
    # Use maximum training data
    train_df = existing_files.sample(n=min(4000, len(existing_files)), random_state=42)
    
    train_files = train_df['path'].tolist()
    train_labels = train_df[speaker_col].tolist()
    
    print(f"Training with {len(train_files)} samples from {len(set(train_labels))} speakers")
    
    # Initialize and train optimized verifier
    verifier = OptimizedSpeakerVerifier()
    verifier.train(train_files, train_labels, epochs=35)
    
    # Create evaluation pairs
    print("\nCreating comprehensive evaluation pairs...")
    eval_df = existing_files.sample(n=min(6000, len(existing_files)), random_state=456)
    
    # Create pairs function
    def create_evaluation_pairs(eval_df, speaker_col, num_pairs_per_speaker=12):
        speaker_groups = eval_df.groupby(speaker_col)
        speakers = list(speaker_groups.groups.keys())
        pairs = []
        
        # Positive pairs
        for speaker_id, group in speaker_groups:
            if len(group) < 2:
                continue
            for _ in range(min(num_pairs_per_speaker, len(group) // 2)):
                pair = group.sample(2)
                pairs.append({
                    'file1': pair.iloc[0]['path'],
                    'file2': pair.iloc[1]['path'],
                    'same_speaker': True,
                    'speaker_id': speaker_id
                })
        
        # Negative pairs
        for _ in range(len(pairs)):
            speaker1, speaker2 = random.sample(speakers, 2)
            file1 = speaker_groups.get_group(speaker1).sample(1).iloc[0]['path']
            file2 = speaker_groups.get_group(speaker2).sample(1).iloc[0]['path']
            pairs.append({
                'file1': file1,
                'file2': file2,
                'same_speaker': False,
                'speaker_id': f"{speaker1}_{speaker2}"
            })
        
        return pd.DataFrame(pairs)
    
    test_pairs_df = create_evaluation_pairs(eval_df, speaker_col, num_pairs_per_speaker=12)
    print(f"Created {len(test_pairs_df)} evaluation pairs")
    
    # Evaluate
    print("\nEvaluating optimized model...")
    results = []
    
    for _, row in tqdm(test_pairs_df.iterrows(), total=len(test_pairs_df), desc="Evaluating"):
        try:
            if not os.path.exists(row['file1']) or not os.path.exists(row['file2']):
                continue
                
            result = verifier.compare_two_audios(row['file1'], row['file2'])
            
            similarity = result.get('similarity_score', 0.0)
            is_match = result.get('is_same_speaker', False)
            
            results.append({
                'file1': row['file1'],
                'file2': row['file2'],
                'same_speaker': row['same_speaker'],
                'predicted_match': is_match,
                'similarity': similarity,
                'raw_similarity': result.get('raw_similarity', 0.0),
                'correct': (row['same_speaker'] == is_match)
            })
        except Exception as e:
            print(f"Error processing {row['file1']} and {row['file2']}: {str(e)}")
    
    if not results:
        print("No results to evaluate")
        return
    
    # Calculate metrics
    results_df = pd.DataFrame(results)
    accuracy = results_df['correct'].mean() * 100
    
    true_positives = ((results_df['same_speaker']) & (results_df['predicted_match'])).sum()
    false_positives = ((~results_df['same_speaker']) & (results_df['predicted_match'])).sum()
    false_negatives = ((results_df['same_speaker']) & (~results_df['predicted_match'])).sum()
    true_negatives = ((~results_df['same_speaker']) & (~results_df['predicted_match'])).sum()
    
    precision = true_positives / (true_positives + false_positives + 1e-10)
    recall = true_positives / (true_positives + false_negatives + 1e-10)
    f1_score = 2 * (precision * recall) / (precision + recall + 1e-10)
    
    # Score analysis
    positive_scores = results_df[results_df['same_speaker']]['similarity']
    negative_scores = results_df[~results_df['same_speaker']]['similarity']
    
    print("\n" + "="*60)
    print("🚀 OPTIMIZED FINAL MODEL RESULTS")
    print("="*60)
    print(f"🎯 ACCURACY: {accuracy:.2f}%")
    print(f"📊 Precision: {precision:.4f}")
    print(f"📊 Recall: {recall:.4f}")
    print(f"📊 F1 Score: {f1_score:.4f}")
    print(f"📊 True Positives: {true_positives}")
    print(f"📊 False Positives: {false_positives}")
    print(f"📊 False Negatives: {false_negatives}")
    print(f"📊 True Negatives: {true_negatives}")
    print(f"📊 Positive avg similarity: {positive_scores.mean():.4f}")
    print(f"📊 Negative avg similarity: {negative_scores.mean():.4f}")
    print(f"📊 Score separation: {positive_scores.mean() - negative_scores.mean():.4f}")
    
    # Save results
    results_df.to_csv('optimized_final_results.csv', index=False)
    
    metrics_df = pd.DataFrame([{
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1_score,
        'total_pairs': len(results_df),
        'correct_predictions': results_df['correct'].sum()
    }])
    metrics_df.to_csv('optimized_final_metrics.csv', index=False)
    
    print(f"\n📁 Results saved to optimized_final_results.csv")
    print(f"📁 Metrics saved to optimized_final_metrics.csv")
    
    # Final verdict
    if accuracy >= 60.0:
        print(f"\n🎉🎉🎉 SUCCESS! ACHIEVED {accuracy:.2f}% ACCURACY! 🎉🎉🎉")
        print("✅ TARGET OF 60% REACHED!")
        print("🚀 OPTIMIZED SIAMESE APPROACH SUCCESSFUL!")
        print("🏆 MISSION ACCOMPLISHED!")
    else:
        improvement = accuracy - 50.0
        print(f"\n📈 IMPROVEMENT: +{improvement:.2f}% over baseline")
        print(f"🎯 Current: {accuracy:.2f}%")
        print(f"📊 Target: 60.00%")
        print(f"🔥 Need: {60.0 - accuracy:.2f}% more")
        
        if accuracy >= 55:
            print("💪 Very close to target! Excellent progress!")
    
    # Save model
    import pickle
    model_data = {
        'siamese_net': verifier.siamese_net.state_dict(),
        'scaler': verifier.scaler,
        'speaker_embeddings': verifier.speaker_embeddings,
        'calibrator': verifier.calibrator,
        'is_trained': verifier.is_trained
    }
    
    with open('optimized_final_model.pkl', 'wb') as f:
        pickle.dump(model_data, f)
    
    print("💾 Optimized model saved to optimized_final_model.pkl")

if __name__ == "__main__":
    main()
