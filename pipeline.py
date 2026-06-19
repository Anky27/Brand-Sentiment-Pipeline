import pandas as pd
import time
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from transformers import pipeline
import matplotlib.pyplot as plt
import config

def load_data_stream(file_path):
    try:
        df = pd.read_csv(file_path)
        print(f"[INFO] Successfully loaded {len(df)} data records.")
        return df
    except FileNotFoundError:
        print(f"[ERROR] Could not find the file at {file_path}.")
        return None

def identify_brand(text):
    lower_text = text.lower()
    if "google" in lower_text:
        return "GOOGLE"
    elif "apple" in lower_text or "iphone" in lower_text:
        return "APPLE"
    return "UNKNOWN"

def start_pipeline():
    df = load_data_stream(config.DATA_PATH)
    if df is None:
        return

    print(f"[AI INFO] Loading embedding model '{config.MODEL_NAME}'...")
    embedding_model = SentenceTransformer(config.MODEL_NAME)
    anchor_embeddings = embedding_model.encode(config.ANCHORS)
    
    print("[AI INFO] Loading Deep Learning Sentiment Pipeline (DistilBERT)...")
    sentiment_pipeline = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")

    processed_records = []

    print("\n--- Starting Live Context-Aware Sentiment Pipeline ---\n")
    
    for index, row in df.iterrows():
        timestamp = row['timestamp']
        raw_text = row['text']
        
        text_embedding = embedding_model.encode([raw_text])
        similarities = cosine_similarity(text_embedding, anchor_embeddings)[0]
        max_similarity = np.max(similarities)
        
        if max_similarity >= config.SIMILARITY_THRESHOLD:
            brand = identify_brand(raw_text)
            
            sentiment_result = sentiment_pipeline(raw_text)[0]
            sentiment_label = sentiment_result['label']
            confidence_score = sentiment_result['score']
            
            numerical_score = confidence_score if sentiment_label == "POSITIVE" else -confidence_score
            
            print(f"✅ [PASSED] | Brand: {brand:7} | Sent: {sentiment_label:8} (Conf: {confidence_score:.2f}) | \"{raw_text}\"")
            
            processed_records.append({
                "timestamp": pd.to_datetime(timestamp),
                "brand": brand,
                "sentiment_score": numerical_score
            })
        else:
            print(f"❌ [DROPPED] | Noise Detected (Score: {max_similarity:.2f}) | \"{raw_text}\"")
        
        time.sleep(config.STREAM_DELAY)
        
    print("\n--- Generating Aggregated Brand Health Metrics ---")
    results_df = pd.DataFrame(processed_records)
    
    if not results_df.empty:
        summary = results_df.groupby('brand').agg(
            total_mentions=('sentiment_score', 'count'),
            avg_sentiment_index=('sentiment_score', 'mean')
        ).reset_index()
        print("\n", summary.to_string(index=False))
        
        # --- PLOTTING DATA VISUALIZATION ---
        print("\n📊 [INFO] Generating real-time sentiment trends visualization...")
        plt.figure(figsize=(10, 5))
        
        # Split data by brand and plot timelines
        for brand in results_df['brand'].unique():
            brand_data = results_df[results_df['brand'] == brand].sort_values('timestamp')
            plt.plot(brand_data['timestamp'], brand_data['sentiment_score'], marker='o', label=brand, linewidth=2)
        
        plt.axhline(0, color='gray', linestyle='--', linewidth=0.8) # Neutral line boundary
        plt.title("Real-Time Brand Sentiment Trend Over Time", fontsize=14, fontweight='bold')
        plt.xlabel("Timeline", fontsize=12)
        plt.ylabel("Sentiment Score (Negative -1 to Positive +1)", fontsize=12)
        plt.legend()
        plt.grid(True, linestyle=':', alpha=0.6)
        plt.tight_layout()
        
        # Save chart automatically to the folder
        plt.savefig("brand_sentiment_trends.png")
        print("💾 [SUCCESS] Visualization exported cleanly to 'brand_sentiment_trends.png'!")
        plt.show()
    else:
        print("[WARNING] No clean data passed through filters to aggregate.")

if __name__ == "__main__":
    start_pipeline()