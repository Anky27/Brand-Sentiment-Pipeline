# Configuration Settings for the Pipeline

DATA_PATH = "brand_data.csv"
STREAM_DELAY = 1.0  

# NLP Model Configuration
MODEL_NAME = "all-MiniLM-L6-v2"

# Adjusted Decision Boundary to eliminate False Negatives
SIMILARITY_THRESHOLD = 0.20

# Optimized Anchor sentences for better semantic alignment
ANCHORS = [
    "technology corporations, enterprise business software, and tech stock market trends",
    "consumer electronic products, mobile phone hardware architecture, system servers, and cloud infrastructure operations"
]