import streamlit as st
import pandas as pd
import time
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from transformers import pipeline
import matplotlib.pyplot as plt
import config

st.set_page_config(page_title="Real-Time Brand Sentiment Engine", layout="wide")
st.title("📊 Real-Time Brand Sentiment Analytics Engine")
st.markdown("This dashboard monitors an incoming live text stream, applies a semantic filter boundary using `all-MiniLM-L6-v2` to eliminate noise, and evaluates enterprise brand health in real time using `DistilBERT` context-aware transformers.")

# Initialize AI models and cache them so they don't reload on every stream refresh
@st.cache_resource
def load_models():
    embedding_model = SentenceTransformer(config.MODEL_NAME)
    anchor_embeddings = embedding_model.encode(config.ANCHORS)
    sentiment_pipeline = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
    return embedding_model, anchor_embeddings, sentiment_pipeline

embedding_model, anchor_embeddings, sentiment_pipeline = load_models()

# Setup layout columns
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📡 Live Ingestion Log Feed")
    log_placeholder = st.empty()

with col2:
    st.subheader("📈 Temporal Sentiment Trends")
    chart_placeholder = st.empty()
    st.subheader("🏢 Summary Metrics")
    metrics_placeholder = st.empty()

# Load source data stream
df = pd.read_csv(config.DATA_PATH)
processed_records = []

# Simulate the real-time stream execution
log_text = ""
for index, row in df.iterrows():
    timestamp = row['timestamp']
    raw_text = row['text']
    
    # Semantic Filter
    text_embedding = embedding_model.encode([raw_text])
    similarities = cosine_similarity(text_embedding, anchor_embeddings)[0]
    max_similarity = np.max(similarities)
    
    if max_similarity >= config.SIMILARITY_THRESHOLD:
        lower_text = raw_text.lower()
        brand = "GOOGLE" if "google" in lower_text else ("APPLE" if "apple" in lower_text or "iphone" in lower_text else "UNKNOWN")
        
        # Deep Learning Sentiment
        sentiment_result = sentiment_pipeline(raw_text)[0]
        sentiment_label = sentiment_result['label']
        confidence_score = sentiment_result['score']
        numerical_score = confidence_score if sentiment_label == "POSITIVE" else -confidence_score
        
        log_text += f"✅ **[PASSED]** | {brand} | {sentiment_label} (Conf: {confidence_score:.2f}) | *\"{raw_text}\"*\n\n"
        
        processed_records.append({
            "timestamp": pd.to_datetime(timestamp),
            "brand": brand,
            "sentiment_score": numerical_score
        })
    else:
        log_text += f"❌ **[DROPPED]** | Noise Detected (Score: {max_similarity:.2f}) | *\"{raw_text}\"*\n\n"
    
    # Update Live UI Logs
    log_placeholder.markdown(log_text)
    
    # Update Live Visualizations dynamically
    if processed_records:
        results_df = pd.DataFrame(processed_records)
        
        # Draw Plot
        fig, ax = plt.subplots(figsize=(7, 3.5))
        for brand in results_df['brand'].unique():
            brand_data = results_df[results_df['brand'] == brand].sort_values('timestamp')
            ax.plot(brand_data['timestamp'], brand_data['sentiment_score'], marker='o', label=brand, linewidth=2)
        ax.axhline(0, color='gray', linestyle='--', linewidth=0.8)
        ax.set_ylabel("Score (-1 to +1)")
        ax.legend()
        ax.grid(True, linestyle=':', alpha=0.6)
        plt.tight_layout()
        chart_placeholder.pyplot(fig)
        plt.close()
        
        # Draw Summary Dataframe Table
        summary = results_df.groupby('brand').agg(
            Mentions=('sentiment_score', 'count'),
            Avg_Sentiment=('sentiment_score', 'mean')
        ).reset_index()
        metrics_placeholder.dataframe(summary, use_container_width=True)
        
    time.sleep(config.STREAM_DELAY)