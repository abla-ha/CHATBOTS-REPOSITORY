"""
Utility functions for the AutoRepair RAG system
"""

import json
from math import radians, cos, sin, asin, sqrt
from typing import Dict, Any, Optional, List
import numpy as np


def haversine(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """Calculate the great circle distance between two points on earth"""
    lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * asin(sqrt(a))
    r = 6371  # Radius of earth in kilometers
    return c * r


def get_rating_value(shop: Dict) -> str:
    """
    Extract rating value from shop data with multiple fallback attempts
    """
    rating_fields = ['rating', 'averageRating', 'stars', 'score', 'overallRating']
    
    for field in rating_fields:
        if field in shop:
            rating = shop[field]
            if rating is not None and rating != "" and rating != "Not available":
                try:
                    if isinstance(rating, (int, float)):
                        return str(rating) if rating > 0 else "Not available"
                    elif isinstance(rating, str) and rating.replace('.', '').isdigit():
                        return rating
                except:
                    pass
    
    return "Not available"


def get_rating_numeric(shop: Dict) -> float:
    """
    Extract numeric rating value from shop data for scoring calculations
    """
    rating_fields = ['rating', 'averageRating', 'stars', 'score', 'overallRating']
    
    for field in rating_fields:
        if field in shop:
            rating = shop[field]
            if rating is not None and rating != "" and rating != "Not available":
                try:
                    if isinstance(rating, (int, float)):
                        return float(rating) if rating > 0 else 0.0
                    elif isinstance(rating, str) and rating.replace('.', '').isdigit():
                        return float(rating)
                except:
                    pass
    
    return 0.0


def get_review_count(shop: Dict) -> int:
    """
    Extract review count from shop data with multiple fallback attempts
    """
    review_fields = ['reviewCount', 'review_count', 'numReviews', 'totalReviews', 'reviews']
    
    for field in review_fields:
        if field in shop:
            count = shop[field]
            if count is not None:
                try:
                    return int(count) if count != "" else 0
                except:
                    pass
    
    return 0


def create_document_text(shop: Dict, country: str, province: str, city: str) -> str:
    """Create a searchable text document from shop data"""
    rating = get_rating_value(shop)
    review_count = get_review_count(shop)
    
    text_parts = [
        f"Shop: {shop.get('name', 'Unknown')}",
        f"Location: {city}, {province}, {country}",
        f"Address: {shop.get('address', 'Not available')}",
        f"Categories: {shop.get('categories', 'Not available')}",
        f"Phone: {shop.get('phone', 'Not available')}",
        f"Rating: {rating} (Reviews: {review_count})",
    ]
    
    if shop.get('snippet'):
        text_parts.append(f"Review Snippet: {shop.get('snippet')}")
        
    return " | ".join(text_parts)


def load_json_data(file_path: str) -> Dict:
    """Load data from JSON file"""
    with open(file_path, 'r') as f:
        return json.load(f)


def save_json_data(data: Any, file_path: str):
    """Save data to JSON file"""
    with open(file_path, 'w') as f:
        json.dump(data, f, indent=2)


def is_followup_query_fallback(query: str, current_context: Dict) -> bool:
    """
    Fallback rule-based method for follow-up detection
    """
    lower_query = query.lower().strip()
    
    # Direct reference terms
    direct_references = [
        "they", "these", "those", "them", "their", "it", "that shop", "this shop",
        "the shops", "the shop", "mentioned", "previous", "above", "listed"
    ]
    
    # Information request terms
    info_requests = [
        "website", "websites", "link", "links", "url", "urls",
        "address", "addresses", "location", "locations", "where",
        "phone", "contact", "number", "hours", "open", "closed",
        "rating", "ratings", "reviews", "more details", "details",
        "tell me more", "more info", "more information", "show me more"
    ]
    
    # Action terms on previous results
    action_terms = [
        "call", "visit", "go to", "directions", "how to get",
        "which one", "compare", "best", "recommend", "suggest"
    ]
    
    # Question words that often indicate follow-up
    followup_questions = [
        "what about", "how about", "which", "what are", "do they", "are they",
        "is it", "can i", "should i", "would you", "any of"
    ]
    
    # Check various conditions
    if any(term in lower_query for term in direct_references):
        return True
        
    if current_context.get("last_shops") and any(term in lower_query for term in info_requests):
        return True
        
    if any(term in lower_query for term in action_terms):
        return True
        
    if any(lower_query.startswith(term) for term in followup_questions):
        return True
        
    # Check for very short queries (likely follow-up)
    if len(lower_query.split()) <= 3 and current_context.get("last_shops"):
        common_short_followups = [
            "websites", "links", "addresses", "phones", "hours", "ratings",
            "more", "details", "info", "which", "best", "recommend"
        ]
        if any(term in lower_query for term in common_short_followups):
            return True
    
    return False


def display_results(results: List[Dict], query: str = ""):
    """Display search results in a formatted table"""
    if not results:
        print("No results found.")
        return
    
    print(f"\n{'='*60}")
    print(f"Found {len(results)} repair shops:")
    print(f"{'='*60}")
    
    for i, result in enumerate(results, 1):
        shop = result["shop"]
        print(f"\n{i}. {shop.get('name', 'Unknown Shop')}")
        print(f"   📍 {shop.get('address', 'Address not available')}")
        print(f"   📞 {shop.get('phone', 'Phone not available')}")
        print(f"   🏷️  {shop.get('categories', 'Categories not available')}")
        print(f"   ⭐ Rating: {get_rating_value(shop)} ({get_review_count(shop)} reviews)")
        
        # Always show website if available
        website = shop.get('businessUrl', shop.get('website', 'Not available'))
        print(f"   🌐 Website: {website}")
        
        if "distance_km" in result:
            print(f"   🚗 Distance: {result['distance_km']:.1f} km")
        
        if shop.get('snippet'):
            print(f"   💬 Review: {shop['snippet']}")
        
        print(f"   🎯 Relevance: {result['similarity_score']:.3f}")
        print(f"   🏆 Overall Score: {result['composite_score']:.3f}")
        