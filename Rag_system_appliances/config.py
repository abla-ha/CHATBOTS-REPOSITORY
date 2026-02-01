"""
Configuration settings for the AutoRepair RAG system
"""

import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# API Configuration
GROQ_API_KEY = ""
MODEL_NAME = "llama-3.3-70b-versatile"

# Model Configuration
SENTENCE_TRANSFORMER_MODEL = 'all-MiniLM-L6-v2'
EMBEDDING_DIM= 384

# Search Configuration
DEFAULT_TOP_K = 5
DEFAULT_MAX_DISTANCE_KM = 50
MAX_HISTORY_LENGTH = 5

# Scoring Weights - Prioritizing rating and localization over distance
SCORING_WEIGHTS = {
    'similarity': 0.30,     # Relevance to query
    'rating': 0.40,         # Quality of service (HIGHEST PRIORITY)
    'review_count': 0.25,   # Reliability/popularity (SECOND PRIORITY)
    'distance': 0.05        # Proximity (LOWEST PRIORITY)
}

# Location reference data for major Canadian cities
CITY_COORDINATES = {
    "toronto": {"lat": 43.651070, "lon": -79.347015},
    "vancouver": {"lat": 49.282729, "lon": -123.120738},
    "montreal": {"lat": 45.501689, "lon": -73.567256},
    "calgary": {"lat": 51.044270, "lon": -114.062019},
    "ottawa": {"lat": 45.421530, "lon": -75.697193},
    "edmonton": {"lat": 53.544389, "lon": -113.490927},
    "quebec city": {"lat": 46.813878, "lon": -71.207981},
    "winnipeg": {"lat": 49.899754, "lon": -97.137494},
    "hamilton": {"lat": 43.255203, "lon": -79.843826},
    "kitchener": {"lat": 43.450301, "lon": -80.483192},
    "london": {"lat": 42.984923, "lon": -81.245277},
    "halifax": {"lat": 44.648764, "lon": -63.575239},
    "victoria": {"lat": 48.428421, "lon": -123.365646},
    "windsor": {"lat": 42.314937, "lon": -83.036363},
    "saskatoon": {"lat": 52.157902, "lon": -106.670547},
    "regina": {"lat": 50.454722, "lon": -104.606667},
    "st. john's": {"lat": 47.561510, "lon": -52.712577},
    "mississauga": {"lat": 43.589045, "lon": -79.644120},
    "brampton": {"lat": 43.683334, "lon": -79.766670},
    "surrey": {"lat": 49.104431, "lon": -122.801094},
    "laval": {"lat": 45.606649, "lon": -73.712409},
    "markham": {"lat": 43.856098, "lon": -79.337021},
    "vaughan": {"lat": 43.797273, "lon": -79.527488},
    "gatineau": {"lat": 45.476545, "lon": -75.701270},
    "longueuil": {"lat": 45.536690, "lon": -73.510200},
    "burnaby": {"lat": 49.248810, "lon": -122.980507},
    "etobicoke": {"lat": 43.654320, "lon": -79.617107}
}

# Environment variable to avoid tokenizers warning
os.environ["TOKENIZERS_PARALLELISM"] = "false"