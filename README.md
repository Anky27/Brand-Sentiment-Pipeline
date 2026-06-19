# Real-Time Brand Sentiment Analytics Engine

An end-to-end NLP data pipeline that ingests, cleans, and monitors real-time text streams for enterprise brands (e.g., Google, Apple). The system uses a sentence-transformer model to isolate relevant corporate signals from conversational noise via semantic vector boundaries and runs text through a deep learning classifier to monitor brand health trends over time.

## Key Features
- **Semantic Text Ingestion:** Simulates live-streaming textual feeds with modular configurations.
- **Vector-Based Noise Filtering:** Utilizes `all-MiniLM-L6-v2` to convert text into 384-dimensional dense vectors, using custom **Cosine Similarity** anchors to drop irrelevant posts (e.g., literal fruit or animal context).
- **Context-Aware Sentiment Evaluation:** Leverages a deep learning `DistilBERT` transformer pipeline to process text context, accurately flagging industry-specific events like "server crashes" or "stock drops" as negative.
- **Dynamic Data Visualization:** Automatically aggregates rolling sentiment metrics into Pandas dataframes and outputs visual pipeline analytics.

## Tech Stack
- **Language:** Python
- **AI/NLP Models:** `sentence-transformers` (`all-MiniLM-L6-v2`), `transformers` (`distilbert-base-uncased-finetuned-sst-2-english`)
- **Data Engineering & Math:** Pandas, NumPy, Scikit-Learn
- **Visualization:** Matplotlib

## Pipeline Output Preview
When the stream pipeline executes, it tracks and maps sentiment trends dynamically, outputting a temporal visualization chart directly to the root workspace folder:

![Brand Sentiment Trends](brand_sentiment_trends.png)

## How To Run

1. Clone the repository:
   ```bash
   git clone [https://github.com/YOUR_GITHUB_USERNAME/Brand-Sentiment-Pipeline.git](https://github.com/YOUR_GITHUB_USERNAME/Brand-Sentiment-Pipeline.git)
   cd Brand-Sentiment-Pipeline

## 🔗 Deployed Live App: [View Live Analytics Dashboard](https://brand-sentiment-pipeline-adzjldp7k6w4qhb32h4s94.streamlit.app/)