"""
Pump Audio Classification Model Trainer
Trains a model to classify pump sounds as normal or abnormal
"""

# ===== CONFIGURATION - CHANGE THESE VALUES =====
NORMAL_FOLDER = "/Users/natechristenson/Desktop/pump_analyzer/pump/id_04/normal"
ABNORMAL_FOLDER = "/Users/natechristenson/Desktop/pump_analyzer/pump/id_04/abnormal"
MODEL_SAVE_PATH = "pump_classifier_model.pkl"
TEST_SIZE = 0.2  # Percentage of data to use for testing (20%)
RANDOM_SEED = 42  # For reproducible results
# ==============================================

import os
import numpy as np
import librosa
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

class PumpAudioClassifier:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = []
        
    def extract_features(self, audio_path, duration=None):
        """
        Extract audio features from a WAV file
        Returns a feature vector
        """
        try:
            # Load audio file
            y, sr = librosa.load(audio_path, duration=duration)
            
            # Extract various audio features
            features = {}
            
            # 1. MFCCs (Mel-frequency cepstral coefficients) - great for audio classification
            mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
            features['mfcc_mean'] = np.mean(mfccs, axis=1)
            features['mfcc_std'] = np.std(mfccs, axis=1)
            
            # 2. Spectral features
            spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
            features['spectral_centroid_mean'] = np.mean(spectral_centroids)
            features['spectral_centroid_std'] = np.std(spectral_centroids)
            
            spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
            features['spectral_rolloff_mean'] = np.mean(spectral_rolloff)
            features['spectral_rolloff_std'] = np.std(spectral_rolloff)
            
            # 3. Zero crossing rate
            zcr = librosa.feature.zero_crossing_rate(y)[0]
            features['zcr_mean'] = np.mean(zcr)
            features['zcr_std'] = np.std(zcr)
            
            # 4. Root Mean Square Energy
            rms = librosa.feature.rms(y=y)[0]
            features['rms_mean'] = np.mean(rms)
            features['rms_std'] = np.std(rms)
            
            # 5. Chroma features
            chroma = librosa.feature.chroma_stft(y=y, sr=sr)
            features['chroma_mean'] = np.mean(chroma)
            features['chroma_std'] = np.std(chroma)
            
            # Flatten all features into a single vector
            feature_vector = []
            for key in sorted(features.keys()):
                if isinstance(features[key], np.ndarray):
                    feature_vector.extend(features[key])
                else:
                    feature_vector.append(features[key])
            
            return np.array(feature_vector)
            
        except Exception as e:
            print(f"Error processing {audio_path}: {str(e)}")
            return None
    
    def load_dataset(self, normal_folder, abnormal_folder):
        """
        Load audio files from both folders and extract features
        """
        print("Loading dataset...")
        X = []
        y = []
        
        # Load normal samples
        print(f"Processing normal samples from: {normal_folder}")
        normal_files = [f for f in os.listdir(normal_folder) if f.endswith('.wav')]
        for i, filename in enumerate(normal_files):
            filepath = os.path.join(normal_folder, filename)
            features = self.extract_features(filepath)
            if features is not None:
                X.append(features)
                y.append(0)  # 0 = normal
            if (i + 1) % 10 == 0:
                print(f"  Processed {i + 1}/{len(normal_files)} normal samples")
        
        # Load abnormal samples
        print(f"Processing abnormal samples from: {abnormal_folder}")
        abnormal_files = [f for f in os.listdir(abnormal_folder) if f.endswith('.wav')]
        for i, filename in enumerate(abnormal_files):
            filepath = os.path.join(abnormal_folder, filename)
            features = self.extract_features(filepath)
            if features is not None:
                X.append(features)
                y.append(1)  # 1 = abnormal
            if (i + 1) % 10 == 0:
                print(f"  Processed {i + 1}/{len(abnormal_files)} abnormal samples")
        
        X = np.array(X)
        y = np.array(y)
        
        print(f"\nDataset loaded:")
        print(f"  Total samples: {len(X)}")
        print(f"  Normal samples: {np.sum(y == 0)}")
        print(f"  Abnormal samples: {np.sum(y == 1)}")
        print(f"  Feature dimensions: {X.shape[1]}")
        
        return X, y
    
    def train(self, normal_folder, abnormal_folder, test_size=0.2, random_state=42):
        """
        Train the classification model
        """
        # Load and prepare data
        X, y = self.load_dataset(normal_folder, abnormal_folder)
        
        # Split into training and testing sets
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"\nTraining set: {len(X_train)} samples")
        print(f"Testing set: {len(X_test)} samples")
        
        # Scale features
        print("\nScaling features...")
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train Random Forest classifier
        print("\nTraining Random Forest classifier...")
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            min_samples_split=5,
            random_state=random_state,
            n_jobs=-1
        )
        self.model.fit(X_train_scaled, y_train)
        
        # Evaluate
        print("\nEvaluating model...")
        train_score = self.model.score(X_train_scaled, y_train)
        test_score = self.model.score(X_test_scaled, y_test)
        
        print(f"Training accuracy: {train_score:.4f}")
        print(f"Testing accuracy: {test_score:.4f}")
        
        # Detailed classification report
        y_pred = self.model.predict(X_test_scaled)
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, 
                                   target_names=['Normal', 'Abnormal']))
        
        print("\nConfusion Matrix:")
        cm = confusion_matrix(y_test, y_pred)
        print(f"                Predicted")
        print(f"              Normal  Abnormal")
        print(f"Actual Normal    {cm[0][0]:4d}    {cm[0][1]:4d}")
        print(f"       Abnormal  {cm[1][0]:4d}    {cm[1][1]:4d}")
        
        return test_score
    
    def predict(self, audio_path):
        """
        Predict if a single audio file is normal or abnormal
        """
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        features = self.extract_features(audio_path)
        if features is None:
            return None, None
        
        features_scaled = self.scaler.transform(features.reshape(1, -1))
        prediction = self.model.predict(features_scaled)[0]
        probability = self.model.predict_proba(features_scaled)[0]
        
        label = "Normal" if prediction == 0 else "Abnormal"
        confidence = probability[prediction]
        
        return label, confidence
    
    def save_model(self, filepath='pump_classifier_model.pkl'):
        """
        Save the trained model and scaler
        """
        if self.model is None:
            raise ValueError("No model to save!")
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"\nModel saved to: {filepath}")
    
    def load_model(self, filepath='pump_classifier_model.pkl'):
        """
        Load a trained model and scaler
        """
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        
        print(f"Model loaded from: {filepath}")


# Main training script
if __name__ == "__main__":
    print("=" * 60)
    print("Pump Audio Classification Model Trainer")
    print("=" * 60)
    print(f"\nConfiguration:")
    print(f"  Normal folder: {NORMAL_FOLDER}")
    print(f"  Abnormal folder: {ABNORMAL_FOLDER}")
    print(f"  Model will be saved to: {MODEL_SAVE_PATH}")
    print(f"  Test size: {TEST_SIZE * 100}%")
    print("=" * 60)
    
    # Create classifier instance
    classifier = PumpAudioClassifier()
    
    # Train the model
    accuracy = classifier.train(NORMAL_FOLDER, ABNORMAL_FOLDER, 
                               test_size=TEST_SIZE, random_state=RANDOM_SEED)
    
    # Save the model
    classifier.save_model(MODEL_SAVE_PATH)
    
    print("\n" + "=" * 60)
    print("Training complete!")
    print(f"Model accuracy: {accuracy:.2%}")
    print("=" * 60)
    
    # Example: Test prediction on a single file
    # Uncomment and modify the line below to test on a specific file
    # test_file = "path/to/test/audio.wav"
    # label, confidence = classifier.predict(test_file)
    # print(f"\nTest prediction: {label} (confidence: {confidence:.2%})")