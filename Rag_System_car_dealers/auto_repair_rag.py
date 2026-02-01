"""
Main AutoRepair RAG System - FIXED VERSION
Integrates all components: config, utils, scoring, and LLM handler
"""

import json
import os
import faiss
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from sentence_transformers import SentenceTransformer
from tabulate import tabulate

# Import custom modules (assuming they exist)
from config import CITY_COORDINATES, EMBEDDING_DIM
from utils import load_json_data, create_document_text, get_rating_value, get_review_count, get_rating_numeric, haversine
from scoring import ShopScorer
from llm_hundler import LLMHandler


class AutoRepairRAG:
    def __init__(self, data_file: str, debug: bool = False):
        """
        Initialize the RAG system with the automotive repair shop data.
        
        Args:
            data_file (str): Path to the JSON file containing shop data
            debug (bool): Enable debug logging
        """
        self.debug = debug
        self.data = load_json_data(data_file)
        self.documents = []
        self.shop_data = []
        self.index = None
        self.embedding_dim = EMBEDDING_DIM
        
        # Initialize SentenceTransformer for embeddings
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Initialize LLM handler
        self.llm_handler = LLMHandler(debug=debug)
        
        # Initialize ShopScorer instance - THIS WAS MISSING!
        self.shop_scorer = ShopScorer(debug=debug)
        
        # Location reference data for major Canadian cities
        self.city_coordinates = CITY_COORDINATES
        
        # Conversation history for context
        self.conversation_history = []
        self.max_history_length = 5
        
        # Track current context for follow-up queries
        self.current_context = {
            "last_query": "",
            "last_shops": [],
            "last_location": None,
            "last_search_type": ""
        }
        
        # Process the data and build FAISS index
        self._process_data()
        self._build_faiss_index()
        
    def _process_data(self):
        """Process the nested data structure to extract shop information"""
        for country, provinces in self.data.items():
            for province, cities in provinces.items():
                for city, city_data in cities.items():
                    for item in city_data:
                        if "leads" in item:
                            for shop in item["leads"]:
                                doc_text = create_document_text(shop, country, province, city)
                                self.documents.append(doc_text)
                                self.shop_data.append({
                                    "shop": shop,
                                    "country": country,
                                    "province": province,
                                    "city": city
                                })
        
        print(f"Processed {len(self.documents)} repair shops")
    
    def _build_faiss_index(self):
        """Build FAISS index from document embeddings"""
        if not self.documents:
            print("No documents to index")
            return
            
        embeddings = self.model.encode(self.documents)
        self.index = faiss.IndexFlatL2(self.embedding_dim)
        self.index.add(np.array(embeddings).astype('float32'))
        
        print(f"Built FAISS index with {self.index.ntotal} vectors")

    def _extract_location_from_query(self, query: str) -> Optional[Dict]:
        """Extract location information from the query"""
        lower_query = query.lower()
        
        # Check for Quebec City specifically (common variations)
        quebec_variations = ['quebec city', 'québec city', 'quebec', 'québec']
        for variation in quebec_variations:
            if variation in lower_query:
                # Quebec City coordinates
                quebec_coords = {"lat": 46.8139, "lon": -71.2080, "name": "Quebec City"}
                self.current_context["last_location"] = quebec_coords
                return quebec_coords
        
        # Check other cities
        for city, coords in self.city_coordinates.items():
            if city.lower() in lower_query:
                location_info = {
                    "name": city, 
                    "lat": coords["lat"], 
                    "lon": coords["lon"]
                }
                self.current_context["last_location"] = location_info
                return coords
                
        # Check if we stored a location from a previous query for follow-ups
        if self.current_context["last_location"]:
            if self._is_followup_query_llm(query):
                print(f"Using previous location context: {self.current_context['last_location']['name']}")
                return {
                    "lat": self.current_context["last_location"]["lat"],
                    "lon": self.current_context["last_location"]["lon"],
                    "name": self.current_context["last_location"]["name"]
                }
                
        return None

    def _is_followup_query_llm(self, query: str) -> bool:
        """
        Use LLM to detect if the current query is a follow-up to previous search results
        """
        # If there's no previous context, it can't be a follow-up
        if not self.current_context.get("last_shops") or not self.current_context.get("last_query"):
            return False
        
        # Get information about the last query and results
        last_query = self.current_context.get("last_query", "")
        last_shops_count = len(self.current_context.get("last_shops", []))
        last_location = self.current_context.get("last_location") or {}
        last_location_name = last_location.get("name", "unknown")
        
        # Get a few shop names from previous results for context
        shop_names = []
        if self.current_context.get("last_shops"):
            shop_names = [shop["shop"].get("name", "Unknown") for shop in self.current_context["last_shops"][:3]]
        
        return self.llm_handler.detect_followup_query(
            query, last_query, last_shops_count, last_location_name, shop_names
        )

    def _is_followup_query_fallback(self, query: str) -> bool:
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
        
        # Check for direct references
        if any(term in lower_query for term in direct_references):
            return True
            
        # Check for information requests (only if we have previous context)
        if self.current_context["last_shops"] and any(term in lower_query for term in info_requests):
            return True
            
        # Check for action terms
        if any(term in lower_query for term in action_terms):
            return True
            
        # Check for follow-up questions
        if any(lower_query.startswith(term) for term in followup_questions):
            return True
            
        # Check for very short queries (likely follow-up)
        if len(lower_query.split()) <= 3 and self.current_context["last_shops"]:
            common_short_followups = [
                "websites", "links", "addresses", "phones", "hours", "ratings",
                "more", "details", "info", "which", "best", "recommend"
            ]
            if any(term in lower_query for term in common_short_followups):
                return True
        
        return False

    def search(self, query: str, top_k: int = 5, max_distance_km: int = 50) -> List[Dict]:
        """
        Enhanced search that prioritizes shops based on composite scoring
        """
        if not self.index or self.index.ntotal == 0:
            return []
            
        # Get embedding for the query
        query_embedding = self.model.encode([query])[0].reshape(1, -1).astype('float32')
        
        # Try to extract location info from the query
        location = self._extract_location_from_query(query)
        
        # Get more candidates for better scoring
        search_k = min(top_k * 3, 50)
        distances, indices = self.index.search(query_embedding, search_k)
        
        candidates = []
        for i, idx in enumerate(indices[0]):
            if idx >= 0 and idx < len(self.shop_data):
                shop_info = self.shop_data[idx].copy()
                
                # Skip shops that are too far if location is specified
                if location and "latitude" in shop_info["shop"] and "longitude" in shop_info["shop"]:
                    try:
                        distance = haversine(
                            float(shop_info["shop"]["longitude"]), 
                            float(shop_info["shop"]["latitude"]),
                            float(location["lon"]), 
                            float(location["lat"])
                        )
                        if distance > max_distance_km:
                            continue
                    except (ValueError, KeyError):
                        pass
                
                candidates.append(shop_info)
        
        # Calculate composite scores for all candidates using the instance method
        for candidate in candidates:
            # FIXED: Use the instance method correctly
            composite_score = self.shop_scorer.calculate_composite_score(
                candidate, query_embedding, location
            )
            
            # Find the document index for this candidate
            doc_index = None
            for idx, shop_data_item in enumerate(self.shop_data):
                if (shop_data_item["shop"] == candidate["shop"] and 
                    shop_data_item["country"] == candidate["country"] and
                    shop_data_item["province"] == candidate["province"] and
                    shop_data_item["city"] == candidate["city"]):
                    doc_index = idx
                    break
            
            if doc_index is not None:
                candidate["document"] = self.documents[doc_index]
        
        # Sort by composite score (highest first)
        results = sorted(candidates, key=lambda x: x["composite_score"], reverse=True)[:top_k]
        
        # Update current context
        self.current_context["last_query"] = query
        self.current_context["last_shops"] = results
        self.current_context["last_search_type"] = "enhanced_scoring"
        
        if self.debug:
            print(f"\n📊 Top {len(results)} results by composite score:")
            for i, result in enumerate(results, 1):
                shop = result["shop"]
                print(f"{i}. {shop.get('name', 'Unknown')} - Score: {result['composite_score']:.3f}")
                print(f"   Rating: {get_rating_value(shop)} ({get_review_count(shop)} reviews)")
        
        return results
    
    def process_query(self, query: str, top_k: int = 5, max_distance_km: int = 50) -> List[Dict]:
        """
        Main query processing method that handles both new searches and follow-up queries
        """
        # Use LLM-based follow-up detection
        is_followup = self._is_followup_query_llm(query)
        
        if is_followup and self.current_context["last_shops"]:
            print(f"🔄 LLM detected follow-up query. Using previous search results ({len(self.current_context['last_shops'])} shops)")
            results = self.current_context["last_shops"]
        else:
            print("🔍 LLM detected new search. Performing enhanced search with rating prioritization...")
            results = self.search(query, top_k=top_k, max_distance_km=max_distance_km)
        
        return results

    def ask_llm(self, query: str, retrieved_shops: List[Dict], preserve_context: bool = True) -> str:
        """Ask the LLM to answer a query based on retrieved shop information and conversation history"""
        # Create context from retrieved shops
        shop_context = "\n\n".join([
            f"Shop Information #{i+1}:\n" +
            f"Name: {shop['shop'].get('name', 'Unknown')}\n" +
            f"Location: {shop['city']}, {shop['province']}, {shop['country']}\n" +
            f"Address: {shop['shop'].get('address', 'Not available')}\n" +
            f"Categories: {shop['shop'].get('categories', 'Not available')}\n" +
            f"Phone: {shop['shop'].get('phone', 'Not available')}\n" +
            f"Rating: {get_rating_value(shop['shop'])} (Reviews: {get_review_count(shop['shop'])})\n" +
            f"Review Snippet: {shop['shop'].get('snippet', 'Not available')}\n" +
            f"Website: {shop['shop'].get('businessUrl', 'Not available')}\n" +
            (f"Distance: {shop['distance_km']:.1f} km\n" if "distance_km" in shop else "") +
            f"Similarity Score: {shop['similarity_score']:.4f}"
            for i, shop in enumerate(retrieved_shops)
        ])
        
        # Prepare location info
        location_info = None
        if self.current_context["last_location"]:
            location_info = {"name": self.current_context["last_location"]["name"]}
        
        # Prepare conversation history context if available
        conversation_history = None
        if self.conversation_history:
            conversation_history = "\n".join([
                f"User: {exchange['query']}\nAssistant: {exchange['response'][:200]}..." if len(exchange['response']) > 200 else f"User: {exchange['query']}\nAssistant: {exchange['response']}"
                for exchange in self.conversation_history[-3:]
            ])
        
        # Check if this is a follow-up query
        is_followup = self._is_followup_query_llm(query)
        
        # Get LLM response
        llm_response = self.llm_handler.get_llm_response(
            query, shop_context, location_info, conversation_history, is_followup
        )
        
        # Update conversation history
        if preserve_context:
            self.conversation_history.append({
                "query": query,
                "response": llm_response,
                "retrieved_shops": [shop["shop"].get("name", "Unknown") for shop in retrieved_shops]
            })
            
            # Keep only the last few exchanges
            if len(self.conversation_history) > self.max_history_length:
                self.conversation_history = self.conversation_history[-self.max_history_length:]
        
        return llm_response

    def display_results(self, results: List[Dict], query: str = ""):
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

    def clear_conversation_history(self):
        """Clear the conversation history and context"""
        self.conversation_history = []
        self.current_context = {
            "last_query": "",
            "last_shops": [],
            "last_location": None,
            "last_search_type": ""
        }
        print("Conversation history and context cleared.")
    
    def save_conversation_history(self, file_path: str):
        """Save conversation history to a file"""
        with open(file_path, 'w') as f:
            json.dump({
                'conversation_history': self.conversation_history,
                'current_context': self.current_context
            }, f, indent=2)
        print(f"Conversation history saved to {file_path}")
    
    def load_conversation_history(self, file_path: str):
        """Load conversation history from a file"""
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
                self.conversation_history = data.get('conversation_history', [])
                self.current_context = data.get('current_context', {
                    "last_query": "",
                    "last_shops": [],
                    "last_location": None,
                    "last_search_type": ""
                })
            print(f"Loaded {len(self.conversation_history)} conversation exchanges from {file_path}")
        except (FileNotFoundError, json.JSONDecodeError) as e:
            print(f"Error loading conversation history: {e}")

    def save_index(self, index_path: str, metadata_path: str):
        """Save the FAISS index and metadata to disk"""
        if self.index:
            faiss.write_index(self.index, index_path)
            with open(metadata_path, 'w') as f:
                json.dump({
                    'documents': self.documents,
                    'shop_data': self.shop_data
                }, f)
            print(f"Saved index to {index_path} and metadata to {metadata_path}")
    
    def load_index(self, index_path: str, metadata_path: str):
        """Load the FAISS index and metadata from disk"""
        self.index = faiss.read_index(index_path)
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
            self.documents = metadata['documents']
            self.shop_data = metadata['shop_data']
        print(f"Loaded index with {self.index.ntotal} vectors and {len(self.documents)} documents")