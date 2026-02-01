"""
Scoring system for ranking auto repair shops
Prioritizes rating and localization over distance
"""

import numpy as np
from typing import Dict, Optional
from sentence_transformers import SentenceTransformer

from utils import get_rating_numeric, get_review_count, haversine, create_document_text
from config import SCORING_WEIGHTS, SENTENCE_TRANSFORMER_MODEL


class ShopScorer:
    def __init__(self, debug: bool = False):
        self.debug = debug
        self.model = SentenceTransformer(SENTENCE_TRANSFORMER_MODEL)
    
    def calculate_composite_score(self, 
                                shop_info: Dict, 
                                query_embedding: np.ndarray, 
                                location: Optional[Dict] = None) -> float:
        """
        Calculate a composite score prioritizing rating and localization over distance
        
        Args:
            shop_info: Dictionary containing shop information
            query_embedding: Query embedding for similarity calculation
            location: Optional location for distance calculation
            
        Returns:
            Composite score (higher is better)
        """
        shop = shop_info["shop"]
        
        # 1. Similarity Score (0-1, higher is better)
        doc_text = create_document_text(
            shop, shop_info["country"], shop_info["province"], shop_info["city"]
        )
        doc_embedding = self.model.encode([doc_text])[0].reshape(1, -1).astype('float32')
        similarity_distance = np.sum((query_embedding - doc_embedding) ** 2)
        similarity_score = 1.0 / (1.0 + similarity_distance)
        
        # 2. Rating Score (0-1, normalized from 0-5 scale) - HIGHEST PRIORITY
        rating = get_rating_numeric(shop)
        # Enhanced rating scoring: higher ratings get exponentially better scores
        if rating > 0:
            # Use exponential scaling to heavily favor high ratings
            rating_score = (rating / 5.0) ** 0.5  # Square root gives more weight to high ratings
            # Bonus for very high ratings (4.5+)
            if rating >= 4.5:
                rating_score = min(rating_score * 1.2, 1.0)
            elif rating >= 4.0:
                rating_score = min(rating_score * 1.1, 1.0)
        else:
            rating_score = 0.05  # Very low score for shops without ratings
        
        # 3. Review Count Score (0-1, using log scale) - SECOND PRIORITY
        review_count = get_review_count(shop)
        if review_count > 0:
            # Enhanced review count scoring with thresholds
            review_score = min(np.log1p(review_count) / np.log1p(500), 1.0)
            # Bonus for shops with substantial review counts
            if review_count >= 100:
                review_score = min(review_score * 1.15, 1.0)
            elif review_count >= 50:
                review_score = min(review_score * 1.1, 1.0)
            elif review_count >= 20:
                review_score = min(review_score * 1.05, 1.0)
        else:
            review_score = 0.1  # Low score for shops without reviews
        
        # 4. Localization Bonus - Check if shop is in the queried city
        localization_bonus = 1.0
        if location and "name" in location:
            queried_city = location["name"].lower()
            shop_city = shop_info["city"].lower()
            
            # Strong bonus for exact city match
            if queried_city == shop_city:
                localization_bonus = 1.3
            # Moderate bonus for nearby cities (you can expand this logic)
            elif self._is_nearby_city(queried_city, shop_city):
                localization_bonus = 1.1
        
        # 5. Distance Score (0-1, closer is better) - LOWEST PRIORITY
        distance_score = 1.0  # Default if no location
        if location and "lat" in location and "longitude" in shop and "latitude" in shop:
            try:
                distance_km = haversine(
                    float(shop["longitude"]), float(shop["latitude"]),
                    float(location["lon"]), float(location["lat"])
                )
                # More gradual distance penalty since it's lower priority
                distance_score = np.exp(-distance_km / 25.0)  # Gentler distance penalty
                shop_info["distance_km"] = distance_km
            except (ValueError, KeyError):
                distance_score = 0.7  # Neutral-low score if coordinates are invalid
        
        # 6. Calculate Weighted Composite Score with Localization Bonus
        base_score = (
            SCORING_WEIGHTS['similarity'] * similarity_score +
            SCORING_WEIGHTS['rating'] * rating_score +
            SCORING_WEIGHTS['review_count'] * review_score +
            SCORING_WEIGHTS['distance'] * distance_score
        )
        
        # Apply localization bonus
        composite_score = base_score * localization_bonus
        
        # Store individual scores for debugging
        shop_info["similarity_score"] = similarity_score
        shop_info["rating_score"] = rating_score
        shop_info["review_score"] = review_score
        shop_info["distance_score"] = distance_score
        shop_info["localization_bonus"] = localization_bonus
        shop_info["composite_score"] = composite_score
        
        if self.debug:
            print(f"🔍 Scoring {shop.get('name', 'Unknown')[:25]}:")
            print(f"   Rating: {rating:.1f}/5.0 → Score: {rating_score:.3f}")
            print(f"   Reviews: {review_count} → Score: {review_score:.3f}")
            print(f"   Similarity: {similarity_score:.3f}")
            print(f"   Distance: {distance_score:.3f}")
            print(f"   Localization: {localization_bonus:.2f}x")
            print(f"   Final Score: {composite_score:.3f}")
            print(f"   City Match: {shop_info['city']} vs {location.get('name', 'N/A') if location else 'N/A'}")
        
        return composite_score
    
    def _is_nearby_city(self, city1: str, city2: str) -> bool:
        """
        Check if two cities are nearby (you can expand this with more sophisticated logic)
        """
        # Simple proximity rules - expand as needed
        toronto_area = ["toronto", "mississauga", "brampton", "markham", "vaughan", "etobicoke"]
        vancouver_area = ["vancouver", "burnaby", "surrey"]
        montreal_area = ["montreal", "laval", "longueuil"]
        
        city_groups = [toronto_area, vancouver_area, montreal_area]
        
        for group in city_groups:
            if city1 in group and city2 in group:
                return True
        
        return False
    
    def filter_by_location_priority(self, 
                                  candidates: list, 
                                  location: Optional[Dict] = None,
                                  max_distance_km: int = 50) -> list:
        """
        Filter candidates by location with priority system:
        1. Exact city match (no distance limit)
        2. Nearby cities (extended distance limit)
        3. Within max_distance_km
        """
        if not location or not candidates:
            return candidates
        
        filtered_candidates = []
        exact_city_matches = []
        nearby_city_matches = []
        distance_matches = []
        
        queried_city = location.get("name", "").lower()
        
        for candidate in candidates:
            shop = candidate["shop"]
            shop_city = candidate["city"].lower()
            
            # Check if we can calculate distance
            can_calculate_distance = (
                "latitude" in shop and "longitude" in shop and
                "lat" in location and "lon" in location
            )
            
            if shop_city == queried_city:
                # Exact city match - highest priority
                exact_city_matches.append(candidate)
            elif self._is_nearby_city(queried_city, shop_city):
                # Nearby city - second priority
                nearby_city_matches.append(candidate)
            elif can_calculate_distance:
                # Check distance for other cities
                try:
                    distance = haversine(
                        float(shop["longitude"]), float(shop["latitude"]),
                        float(location["lon"]), float(location["lat"])
                    )
                    if distance <= max_distance_km:
                        distance_matches.append(candidate)
                except (ValueError, KeyError):
                    # Include shops with invalid coordinates as lowest priority
                    distance_matches.append(candidate)
            else:
                # Include shops without coordinates as lowest priority
                distance_matches.append(candidate)
        
        # Combine results with priority: exact city → nearby cities → distance matches
        filtered_candidates = exact_city_matches + nearby_city_matches + distance_matches
        
        if self.debug:
            print(f"🏙️ Location filtering for '{queried_city}':")
            print(f"   Exact city matches: {len(exact_city_matches)}")
            print(f"   Nearby city matches: {len(nearby_city_matches)}")
            print(f"   Distance matches: {len(distance_matches)}")
            print(f"   Total filtered: {len(filtered_candidates)}")
        
        return filtered_candidates