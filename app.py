"""
Pump Audio Classifier Web Application
Upload and classify pump audio recordings as normal or abnormal
"""

import streamlit as st
import numpy as np
import librosa
import pickle
import tempfile
import os
from io import BytesIO
import plotly.graph_objects as go

# Page configuration
st.set_page_config(
    page_title="Pump Audio Classifier",
    page_icon="🔊",
    layout="wide"
)

@st.cache_resource
def load_model(model_path='pump_classifier_model.pkl'):
    """Load the trained model and scaler"""
    try:
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)
        return model_data['model'], model_data['scaler']
    except FileNotFoundError:
        st.error(f"Model file not found: {model_path}")
        return None, None
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None, None

def extract_features(audio_path):
    """Extract audio features from a WAV file"""
    try:
        y, sr = librosa.load(audio_path, duration=None)
        
        features = {}
        
        # MFCCs
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        features['mfcc_mean'] = np.mean(mfccs, axis=1)
        features['mfcc_std'] = np.std(mfccs, axis=1)
        
        # Spectral features
        spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        features['spectral_centroid_mean'] = np.mean(spectral_centroids)
        features['spectral_centroid_std'] = np.std(spectral_centroids)
        
        spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
        features['spectral_rolloff_mean'] = np.mean(spectral_rolloff)
        features['spectral_rolloff_std'] = np.std(spectral_rolloff)
        
        # Zero crossing rate
        zcr = librosa.feature.zero_crossing_rate(y)[0]
        features['zcr_mean'] = np.mean(zcr)
        features['zcr_std'] = np.std(zcr)
        
        # RMS Energy
        rms = librosa.feature.rms(y=y)[0]
        features['rms_mean'] = np.mean(rms)
        features['rms_std'] = np.std(rms)
        
        # Chroma features
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        features['chroma_mean'] = np.mean(chroma)
        features['chroma_std'] = np.std(chroma)
        
        # Flatten features
        feature_vector = []
        for key in sorted(features.keys()):
            if isinstance(features[key], np.ndarray):
                feature_vector.extend(features[key])
            else:
                feature_vector.append(features[key])
        
        return np.array(feature_vector), y, sr
        
    except Exception as e:
        st.error(f"Error processing audio: {str(e)}")
        return None, None, None

def create_waveform_plot(y, sr):
    """Create an interactive waveform plot"""
    time = np.linspace(0, len(y) / sr, len(y))
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=time, 
        y=y,
        mode='lines',
        line=dict(color='#1f77b4', width=1),
        name='Waveform'
    ))
    
    fig.update_layout(
        title="Audio Waveform",
        xaxis_title="Time (seconds)",
        yaxis_title="Amplitude",
        height=300,
        margin=dict(l=50, r=50, t=50, b=50)
    )
    
    return fig

def create_spectrogram_plot(y, sr):
    """Create a spectrogram plot"""
    D = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
    
    fig = go.Figure(data=go.Heatmap(
        z=D,
        colorscale='Viridis',
        showscale=True
    ))
    
    fig.update_layout(
        title="Spectrogram",
        xaxis_title="Time Frame",
        yaxis_title="Frequency Bin",
        height=300,
        margin=dict(l=50, r=50, t=50, b=50)
    )
    
    return fig

def main():
    # Header
    st.title("🔊 Pump Audio Classifier")
    st.markdown("Upload pump audio recordings to classify them as **Normal** or **Abnormal**")
    
    # Sidebar
    with st.sidebar:
        st.header("ℹ️ About")
        st.markdown("""
        This application uses machine learning to classify pump sounds.
        
        **How to use:**
        1. Upload a WAV audio file
        2. View the analysis
        3. Get classification result
        
        **Model Features:**
        - MFCCs (Mel-frequency coefficients)
        - Spectral features
        - Energy characteristics
        - Zero-crossing rate
        """)
        
        st.header("⚙️ Settings")
        model_path = st.text_input("Model Path", value="pump_classifier_model.pkl")
        show_visualizations = st.checkbox("Show Audio Visualizations", value=True)
    
    # Load model
    model, scaler = load_model(model_path)
    
    if model is None or scaler is None:
        st.error("⚠️ Model not loaded. Please ensure the model file exists and the path is correct.")
        st.info("Train your model first using the training script, then place 'pump_classifier_model.pkl' in the same directory as this app.")
        return
    
    st.success("✅ Model loaded successfully!")
    
    # File upload
    st.header("📁 Upload Audio File")
    uploaded_file = st.file_uploader(
        "Choose a WAV file", 
        type=['wav'],
        help="Upload a pump audio recording in WAV format"
    )
    
    if uploaded_file is not None:
        # Create columns for layout
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("🎵 Audio Player")
            st.audio(uploaded_file, format='audio/wav')
        
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_path = tmp_file.name
        
        try:
            # Extract features and audio data
            with st.spinner("Analyzing audio..."):
                features, y, sr = extract_features(tmp_path)
            
            if features is not None:
                # Make prediction
                features_scaled = scaler.transform(features.reshape(1, -1))
                prediction = model.predict(features_scaled)[0]
                probabilities = model.predict_proba(features_scaled)[0]
                
                # Display results
                with col2:
                    st.subheader("🎯 Classification Result")
                    
                    if prediction == 0:
                        st.success("### ✅ NORMAL")
                        confidence = probabilities[0]
                    else:
                        st.error("### ⚠️ ABNORMAL")
                        confidence = probabilities[1]
                    
                    st.metric("Confidence", f"{confidence:.1%}")
                    
                    # Probability bars
                    st.markdown("**Class Probabilities:**")
                    st.progress(probabilities[0], text=f"Normal: {probabilities[0]:.1%}")
                    st.progress(probabilities[1], text=f"Abnormal: {probabilities[1]:.1%}")
                
                # Visualizations
                if show_visualizations:
                    st.header("📊 Audio Analysis")
                    
                    # Audio info
                    duration = len(y) / sr
                    st.info(f"**Duration:** {duration:.2f} seconds | **Sample Rate:** {sr} Hz | **Samples:** {len(y):,}")
                    
                    # Waveform
                    st.plotly_chart(create_waveform_plot(y, sr), use_container_width=True)
                    
                    # Spectrogram
                    st.plotly_chart(create_spectrogram_plot(y, sr), use_container_width=True)
                
                # Feature details (expandable)
                with st.expander("🔍 View Extracted Features"):
                    st.write(f"**Total features extracted:** {len(features)}")
                    
                    # Display feature importance if available
                    if hasattr(model, 'feature_importances_'):
                        feature_importance = model.feature_importances_
                        top_indices = np.argsort(feature_importance)[-10:][::-1]
                        
                        st.write("**Top 10 Most Important Features:**")
                        for i, idx in enumerate(top_indices, 1):
                            st.write(f"{i}. Feature {idx}: {feature_importance[idx]:.4f}")
                
        except Exception as e:
            st.error(f"Error during classification: {str(e)}")
        
        finally:
            # Clean up temporary file
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
    
    # Batch processing section
    st.header("📦 Batch Processing")
    with st.expander("Upload multiple files for batch classification"):
        batch_files = st.file_uploader(
            "Choose multiple WAV files",
            type=['wav'],
            accept_multiple_files=True,
            key="batch"
        )
        
        if batch_files:
            if st.button("Classify All Files"):
                results = []
                progress_bar = st.progress(0)
                
                for i, file in enumerate(batch_files):
                    with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_file:
                        tmp_file.write(file.getvalue())
                        tmp_path = tmp_file.name
                    
                    try:
                        features, _, _ = extract_features(tmp_path)
                        if features is not None:
                            features_scaled = scaler.transform(features.reshape(1, -1))
                            prediction = model.predict(features_scaled)[0]
                            confidence = model.predict_proba(features_scaled)[0][prediction]
                            
                            results.append({
                                'Filename': file.name,
                                'Classification': 'Normal' if prediction == 0 else 'Abnormal',
                                'Confidence': f"{confidence:.1%}"
                            })
                    finally:
                        if os.path.exists(tmp_path):
                            os.unlink(tmp_path)
                    
                    progress_bar.progress((i + 1) / len(batch_files))
                
                # Display results table
                import pandas as pd
                df = pd.DataFrame(results)
                st.dataframe(df, use_container_width=True)
                
                # Summary statistics
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Total Files", len(results))
                with col2:
                    normal_count = sum(1 for r in results if r['Classification'] == 'Normal')
                    st.metric("Normal", normal_count)
                with col3:
                    abnormal_count = len(results) - normal_count
                    st.metric("Abnormal", abnormal_count)

if __name__ == "__main__":
    main()