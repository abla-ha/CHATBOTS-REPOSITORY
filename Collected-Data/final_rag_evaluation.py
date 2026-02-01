import json
import os
import re
import requests
import time
import random
from typing import List, Dict, Any
from groq import Groq
from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
from typing import List, Dict, Any
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, WebDriverException

# BERTScore imports
try:
    from bert_score import score as bert_score
    BERTSCORE_AVAILABLE = True
    print("✅ BERTScore is available")
except ImportError:
    BERTSCORE_AVAILABLE = False
    print("⚠️ BERTScore not installed. Run: pip install bert-score")


class ActionabilityScorer:
    """Enhanced actionability scoring with Selenium browser testing"""
    
    def __init__(self, enable_url_verification=True, use_selenium=True, headless=False):
        self.enable_url_verification = enable_url_verification
        self.use_selenium = use_selenium
        self.headless = headless
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        
        # Initialize Selenium driver if needed
        self.driver = None
        if self.use_selenium:
            self.setup_selenium_driver()
    
    def setup_selenium_driver(self):
        """Setup Selenium Chrome driver"""
        try:
            chrome_options = Options()
            if self.headless:
                chrome_options.add_argument("--headless")
            else:
                print("🌐 Browser will open in visible mode - you can watch the link testing!")
            
            # Add other useful options
            chrome_options.add_argument("--no-sandbox")
            chrome_options.add_argument("--disable-dev-shm-usage")
            chrome_options.add_argument("--disable-gpu")
            chrome_options.add_argument("--window-size=1920,1080")
            chrome_options.add_argument("--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36")
            
            self.driver = webdriver.Chrome(options=chrome_options)
            self.driver.set_page_load_timeout(10)
            print("✅ Selenium Chrome driver initialized successfully")
            
        except Exception as e:
            print(f"⚠️ Failed to initialize Selenium driver: {e}")
            print("📝 Falling back to requests-based verification")
            self.use_selenium = False
            self.driver = None
    
    def verify_urls_with_selenium(self, response_text):
        """Verify URLs using Selenium browser"""
        if not self.driver:
            return self.verify_urls_requests(response_text)
        
        urls = re.findall(r'https?://[^\s\)]+', response_text)
        if not urls:
            return 50
        
        print(f"🔍 Testing {len(urls)} URLs with Selenium (headless={self.headless})")
        
        working_count = 0
        total_tested = 0
        
        for i, url in enumerate(urls[:5]):  # Test up to 5 URLs
            try:
                print(f"📊 Testing URL {i+1}: {url}")
                
                # Navigate to URL
                self.driver.get(url)
                
                # Wait a bit for page to load
                time.sleep(2)
                
                # Get page title and check if it's meaningful
                page_title = self.driver.title
                page_source_length = len(self.driver.page_source)
                
                print(f"   📄 Page title: {page_title[:100]}...")
                print(f"   📏 Page source length: {page_source_length} chars")
                
                # Enhanced scoring based on page characteristics
                score = 0
                
                # Check if page loaded successfully
                if page_source_length > 1000:
                    score += 0.4
                
                # Check for meaningful title
                if page_title and len(page_title) > 5 and page_title != "404" and "error" not in page_title.lower():
                    score += 0.3
                
                # Check for business-related content
                page_text = self.driver.page_source.lower()
                business_indicators = [
                    'contact', 'phone', 'address', 'hours', 'service', 'repair',
                    'automotive', 'mechanic', 'garage', 'reviews', 'rating',
                    'location', 'about us', 'services'
                ]
                
                found_indicators = sum(1 for indicator in business_indicators if indicator in page_text)
                if found_indicators >= 3:
                    score += 0.3
                elif found_indicators >= 1:
                    score += 0.1
                
                # Check for 404 or error pages
                if "404" in page_text or "page not found" in page_text or "error" in page_title.lower():
                    score = 0
                
                working_count += score
                total_tested += 1
                
                print(f"   🎯 URL score: {score:.2f}")
                
                # Small delay between requests to be respectful
                time.sleep(1)
                
            except TimeoutException:
                print(f"   ⏰ Timeout loading {url}")
                total_tested += 1
            except WebDriverException as e:
                print(f"   ❌ WebDriver error for {url}: {e}")
                total_tested += 1
            except Exception as e:
                print(f"   ❌ Error testing {url}: {e}")
                total_tested += 1
        
        if total_tested == 0:
            return 50
        
        final_score = min(100, (working_count / total_tested) * 100)
        print(f"🏆 Final URL verification score: {final_score:.2f}")
        return final_score
    
    def verify_urls_requests(self, response_text):
        """Fallback URL verification using requests"""
        print("📡 Using requests-based URL verification")
        urls = re.findall(r'https?://[^\s\)]+', response_text)
        if not urls:
            return 50
        
        working_count = 0
        for url in urls[:3]:  # Limit to 3 URLs for performance
            try:
                response = requests.get(url, timeout=5, headers=self.headers)
                if response.status_code == 200:
                    working_count += 1
                elif response.status_code == 403:  # Often means real site blocking bots
                    working_count += 0.7
            except:
                pass
        
        return min(100, (working_count / min(len(urls), 3)) * 100)
    
    def verify_urls(self, response_text):
        """Main URL verification method"""
        if not self.enable_url_verification:
            return 50
        
        if self.use_selenium and self.driver:
            return self.verify_urls_with_selenium(response_text)
        else:
            return self.verify_urls_requests(response_text)
    
    def analyze_business_details(self, response_text):
        """Analyze business information quality with enhanced patterns"""
        print("🏢 Analyzing business details...")
        
        # Multiple patterns for business information
        patterns = [
            r'\d+\.\s*\*\*(.*?)\*\*.*?\((.*?)\)',  # Original pattern
            r'\*\*(.*?)\*\*.*?Address:\s*(.*?)(?:\n|$)',  # Address pattern
            r'(.*?)\s*-\s*(.+(?:Street|Ave|Road|Blvd|Dr|Way|Rd).*?)(?:\n|$)',  # Street address pattern
        ]
        
        all_businesses = []
        for pattern in patterns:
            businesses = re.findall(pattern, response_text, re.DOTALL | re.IGNORECASE)
            all_businesses.extend(businesses)
        
        if not all_businesses:
            print("   ❌ No business details found")
            return 30
        
        print(f"   📊 Found {len(all_businesses)} business entries")
        
        score = 0
        for i, (name, address) in enumerate(all_businesses):
            print(f"   🏪 Business {i+1}: {name.strip()}")
            print(f"      📍 Address: {address.strip()[:100]}...")
            
            business_score = 0
            
            # Enhanced Canadian postal code pattern (more flexible)
            if re.search(r'[A-Z]\d[A-Z]\s*\d[A-Z]\d', address.upper()):
                business_score += 25
                print("      ✅ Canadian postal code found")
            
            # US ZIP code pattern
            if re.search(r'\b\d{5}(-\d{4})?\b', address):
                business_score += 20
                print("      ✅ US ZIP code found")
            
            # Canadian provinces (full names and abbreviations)
            provinces = [
                'ON', 'BC', 'AB', 'MB', 'SK', 'QC', 'NB', 'NS', 'PE', 'NL', 'YT', 'NT', 'NU',
                'Ontario', 'British Columbia', 'Alberta', 'Manitoba', 'Saskatchewan', 
                'Quebec', 'New Brunswick', 'Nova Scotia', 'Prince Edward Island', 
                'Newfoundland', 'Yukon', 'Northwest Territories', 'Nunavut'
            ]
            if any(prov.lower() in address.lower() for prov in provinces):
                business_score += 25
                print("      ✅ Canadian province found")
            
            # US states check
            us_states = ['CA', 'NY', 'TX', 'FL', 'IL', 'PA', 'OH', 'MI', 'GA', 'NC']  # Sample
            if any(state in address.upper() for state in us_states):
                business_score += 20
                print("      ✅ US state found")
            
            # Street indicators
            street_indicators = ['street', 'ave', 'avenue', 'road', 'blvd', 'boulevard', 'dr', 'drive', 'way', 'rd']
            if any(indicator in address.lower() for indicator in street_indicators):
                business_score += 15
                print("      ✅ Street indicator found")
            
            # Realistic business name check
            name_clean = name.strip()
            if 2 <= len(name_clean.split()) <= 8 and not name_clean.isupper() and len(name_clean) > 3:
                business_score += 15
                print("      ✅ Realistic business name")
            
            # Phone number in address
            if re.search(r'\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}', address):
                business_score += 10
                print("      ✅ Phone number found")
            
            print(f"      🎯 Business score: {business_score}/100")
            score += business_score
        
        final_score = min(100, score / len(all_businesses))
        print(f"🏆 Final business details score: {final_score:.2f}")
        return final_score
    
    def analyze_ratings(self, response_text):
        """Analyze ratings realism with enhanced patterns"""
        print("⭐ Analyzing ratings...")
        
        rating_patterns = [
            r'Rating:\s*([\d.]+).*?Reviews?:\s*(\d+)',
            r'Rating:\s*([\d.]+).*?\((\d+)\s*reviews?\)',
            r'([\d.]+)/5.*?(\d+)\s+reviews?',
            r'([\d.]+)\s*stars?.*?(\d+)\s*reviews?',
            r'⭐\s*([\d.]+).*?(\d+)\s*reviews?'
        ]
        
        ratings = []
        for pattern in rating_patterns:
            found = re.findall(pattern, response_text, re.IGNORECASE)
            ratings.extend(found)
        
        if not ratings:
            print("   ❌ No ratings found")
            return 50
        
        print(f"   📊 Found {len(ratings)} rating entries")
        
        realistic_count = 0
        total_ratings = len(ratings)
        
        for i, (rating, review_count) in enumerate(ratings):
            try:
                rating_val = float(rating)
                review_val = int(review_count)
                
                print(f"   ⭐ Rating {i+1}: {rating_val}/5 with {review_val} reviews")
                
                # Enhanced realism check
                is_realistic = True
                
                # Basic range check
                if not (1.0 <= rating_val <= 5.0):
                    is_realistic = False
                    print("      ❌ Rating out of range")
                
                # Suspicious patterns
                if rating_val >= 4.9 and review_val < 5:
                    is_realistic = False
                    print("      ❌ Suspiciously high rating with few reviews")
                
                if rating_val == 5.0 and review_val > 100:
                    is_realistic = False
                    print("      ❌ Perfect rating with many reviews (suspicious)")
                
                # Very low ratings with many reviews (also suspicious for businesses)
                if rating_val < 2.0 and review_val > 50:
                    is_realistic = False
                    print("      ❌ Very low rating with many reviews (suspicious)")
                
                # Round numbers are sometimes suspicious
                if rating_val in [1.0, 2.0, 3.0, 4.0, 5.0] and review_val % 10 == 0 and review_val > 50:
                    is_realistic = False
                    print("      ❌ Suspiciously round numbers")
                
                if is_realistic:
                    realistic_count += 1
                    print("      ✅ Rating appears realistic")
                
            except ValueError:
                print(f"      ❌ Invalid rating format: {rating}, {review_count}")
                continue
        
        final_score = (realistic_count / total_ratings) * 100 if total_ratings > 0 else 0
        print(f"🏆 Final ratings score: {final_score:.2f}")
        return final_score
    
    def analyze_content_quality(self, response_text):
        """Enhanced content quality analysis"""
        print("📝 Analyzing content quality...")
        
        quality_indicators = []
        
        # Length check
        length_good = len(response_text) > 500
        quality_indicators.append(length_good)
        print(f"   📏 Length ({len(response_text)} chars): {'✅' if length_good else '❌'}")
        
        # Formatting check
        formatting_good = '**' in response_text or '*' in response_text
        quality_indicators.append(formatting_good)
        print(f"   🎨 Formatting: {'✅' if formatting_good else '❌'}")
        
        # Ratings mentioned
        ratings_mentioned = 'Rating:' in response_text or 'rating' in response_text.lower() or '⭐' in response_text
        quality_indicators.append(ratings_mentioned)
        print(f"   ⭐ Ratings mentioned: {'✅' if ratings_mentioned else '❌'}")
        
        # URLs present
        urls_present = 'http' in response_text
        quality_indicators.append(urls_present)
        print(f"   🔗 URLs present: {'✅' if urls_present else '❌'}")
        
        # Address information
        address_mentioned = 'Address' in response_text or 'address' in response_text.lower()
        quality_indicators.append(address_mentioned)
        print(f"   📍 Address mentioned: {'✅' if address_mentioned else '❌'}")
        
        # Structure (newlines)
        good_structure = response_text.count('\n') > 10
        quality_indicators.append(good_structure)
        print(f"   📋 Good structure: {'✅' if good_structure else '❌'}")
        
        # Business-specific terms
        business_terms = ['service', 'repair', 'mechanic', 'garage', 'automotive', 'shop', 'center', 'specialist']
        business_terms_found = sum(1 for term in business_terms if term in response_text.lower())
        business_relevant = business_terms_found >= 2
        quality_indicators.append(business_relevant)
        print(f"   🔧 Business relevance ({business_terms_found} terms): {'✅' if business_relevant else '❌'}")
        
        # Contact information
        has_phone = bool(re.search(r'\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}', response_text))
        quality_indicators.append(has_phone)
        print(f"   📞 Phone numbers: {'✅' if has_phone else '❌'}")
        
        content_score = (sum(quality_indicators) / len(quality_indicators)) * 100
        print(f"🏆 Content quality score: {content_score:.2f}")
        return content_score
    
    def calculate_actionability_score(self, response_text):
        """Calculate overall actionability score with detailed breakdown"""
        print(f"\n🎯 CALCULATING ACTIONABILITY SCORE")
        print("="*50)
        
        if not response_text or len(response_text.strip()) < 50:
            print("❌ Response too short or empty")
            return 0.0
        
        print(f"📄 Response length: {len(response_text)} characters")
        
        # Individual component scores
        url_score = self.verify_urls(response_text)
        business_score = self.analyze_business_details(response_text)
        rating_score = self.analyze_ratings(response_text)
        content_score = self.analyze_content_quality(response_text)
        
        print(f"\n📊 SCORE BREAKDOWN:")
        print(f"   🔗 URL Score: {url_score:.2f}")
        print(f"   🏢 Business Score: {business_score:.2f}")
        print(f"   ⭐ Rating Score: {rating_score:.2f}")
        print(f"   📝 Content Score: {content_score:.2f}")
        
        # Updated weighted average (giving more weight to URL and business scores)
        actionability_score = (
            url_score * 0.30 +      # Increased from 0.25
            business_score * 0.40 + # Increased from 0.35
            rating_score * 0.20 +   # Decreased from 0.25
            content_score * 0.10    # Decreased from 0.15
        ) / 100.0
        
        print(f"\n🏆 FINAL ACTIONABILITY SCORE: {actionability_score:.4f}")
        print("="*50)
        
        return actionability_score
    
    def close_driver(self):
        """Close Selenium driver"""
        if self.driver:
            try:
                self.driver.quit()
                print("✅ Selenium driver closed")
            except:
                pass

# Example usage function to test a single response
def test_actionability_scorer():
    """Test the enhanced actionability scorer"""
    # Sample response to test
    sample_response = """
    Here are some great automotive repair shops in Toronto:

    1. **Mike's Auto Repair** (123 Queen Street West, Toronto, ON M5H 2M9)
       Rating: 4.5 (127 reviews)
       Phone: (416) 555-0123
       https://www.mikesautorepair.ca

    2. **Downtown Garage** (456 King Street East, Toronto, ON M5A 1L6)
       Rating: 4.2 (89 reviews)
       Phone: (416) 555-0456
       https://www.downtowngarage.com

    3. **Toronto Auto Center** (789 Dundas Street West, Toronto, ON M6J 1V1)
       Rating: 4.7 (203 reviews)
       Phone: (416) 555-0789
       https://www.torontoautocenter.ca
    """
    
    print("🧪 TESTING ENHANCED ACTIONABILITY SCORER")
    print("="*60)
    
    # Test with headless=False to see browser in action
    scorer = ActionabilityScorer(
        enable_url_verification=True, 
        use_selenium=True, 
        headless=False  # Set to True to run headless
    )
    
    try:
        score = scorer.calculate_actionability_score(sample_response)
        print(f"\n🎯 Final actionability score: {score:.4f}")
    finally:
        scorer.close_driver()


class StreamlinedRAGEvaluator:
    def __init__(self, evaluation_data_file: str, use_bertscore: bool = True):
        """Streamlined evaluator with support for multiple models using existing RAG responses"""
        self.evaluation_data = self._load_evaluation_data(evaluation_data_file)
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.use_bertscore = use_bertscore and BERTSCORE_AVAILABLE
        self.actionability_scorer = ActionabilityScorer()
        
        # Initialize Groq client
        self.client = Groq(api_key="")
        
        print(f"✅ Loaded {len(self.evaluation_data)} queries")
        print(f"🎯 BERTScore: {'Enabled' if self.use_bertscore else 'Disabled'}")
        print(f"🔍 Using existing RAG responses from JSON file")
        print(f"⚖️ EQUAL WEIGHTING: All models evaluated equally")

    def _load_evaluation_data(self, file_path: str) -> List[Dict]:
        """Load evaluation data from JSON file"""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Handle different data structures
        if 'evaluation_dataset' in data and 'queries' in data['evaluation_dataset']:
            queries = data['evaluation_dataset']['queries']
        elif 'queries' in data:
            queries = data['queries']
        else:
            queries = data if isinstance(data, list) else []
        
        converted_data = []
        for query in queries:
            converted_item = {
                'prompt': query.get('query', query.get('question', '')),
                'ground_truth': query.get('ground_truth', ''),
                'base_llm_response': query.get('llm_baseline_response', ''),
                'rag_response': query.get('rag_system', ''),  # Using existing RAG response
                'query_id': query.get('query_id', ''),
                'topic_category': query.get('topic_category', ''),
            }
            converted_data.append(converted_item)
        
        return converted_data

    def generate_base_llm_response(self, prompt: str) -> str:
        """Generate baseline LLM response using a simpler model"""
        try:
            response = self.client.chat.completions.create(
                model="llama3-8b-8192",  # Using a simpler model as baseline
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that provides information about local businesses and services."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=1500,
                temperature=0.3
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"Error generating base LLM response: {e}")
            return ""

    def generate_deepseek_response(self, prompt: str) -> str:
        """Generate response using DeepSeek-R1-Distill-Llama-70B"""
        try:
            response = self.client.chat.completions.create(
                model="deepseek-r1-distill-llama-70b",
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that provides detailed, accurate information about local businesses and services."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=1500,
                temperature=0.3
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"Error generating DeepSeek response: {e}")
            return ""

    def generate_qwen_response(self, prompt: str) -> str:
        """Generate response using Qwen-QWQ-32B (updated working model)"""
        try:
            response = self.client.chat.completions.create(
                model="openai/gpt-oss-20b",
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that provides detailed, accurate information about local businesses and services."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=1500,
                temperature=0.3
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"Error generating Qwen response: {e}")
            return ""

    def generate_mistral_response(self, prompt: str) -> str:
        """Generate response using Mistral-Saba-24B"""
        try:
            response = self.client.chat.completions.create(
                model="qwen/qwen3-32b",
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that provides detailed, accurate information about local businesses and services."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=1500,
                temperature=0.3
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"Error generating Mistral response: {e}")
            return ""

    def generate_gemma_response(self, prompt: str) -> str:
        """Generate response using Gemma2-9B-IT"""
        try:
            response = self.client.chat.completions.create(
                model="gemma2-9b-it",
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that provides detailed, accurate information about local businesses and services."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=1500,
                temperature=0.3
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"Error generating Gemma response: {e}")
            return ""

    def calculate_semantic_similarity(self, response: str, ground_truth: str) -> float:
        """Calculate semantic similarity between response and ground truth"""
        if not response or not ground_truth:
            return 0.0
        
        try:
            embeddings = self.embedding_model.encode([response, ground_truth])
            similarity = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
            return float(similarity)
        except Exception as e:
            print(f"Error calculating similarity: {e}")
            return 0.0

    def calculate_bertscore_batch(self, candidates: List[str], references: List[str]) -> Dict:
        """Calculate BERTScore for batch of responses"""
        if not self.use_bertscore or not candidates or not references:
            return {'f1': [0.0] * len(candidates)}
        
        try:
            P, R, F1 = bert_score(candidates, references, lang='en', verbose=False)
            return {'f1': F1.tolist()}
        except Exception as e:
            print(f"Error calculating BERTScore: {e}")
            return {'f1': [0.0] * len(candidates)}

    def calculate_overall_score(self, semantic_sim: float, bert_f1: float, actionability: float, model_type: str = None) -> float:
        """
        Actionability 50%, Semantic 25%, BERTScore 25%
        """
        
        weighted_score = (semantic_sim * 0.25 + bert_f1 * 0.25 + actionability * 0.50)
            
        return weighted_score

    def debug_json_structure(self):
        """Debug function to check JSON structure"""
        print("🔍 DEBUGGING JSON STRUCTURE")
        print("="*50)
        
        if not self.evaluation_data:
            print("❌ No data loaded!")
            return
            
        print(f"📊 Total entries: {len(self.evaluation_data)}")
        
        # Check first entry
        first_entry = self.evaluation_data[0]
        print(f"\n📋 First entry keys: {list(first_entry.keys())}")
        
        # Check what fields are available
        fields_to_check = ['prompt', 'ground_truth', 'rag_response', 'query_id', 'topic_category']
        print(f"\n✓ Field availability:")
        for field in fields_to_check:
            available = sum(1 for entry in self.evaluation_data if entry.get(field))
            print(f"  {field}: {available}/{len(self.evaluation_data)} entries")
        
        # Show sample data
        print(f"\n📝 Sample data from first entry:")
        for key, value in first_entry.items():
            if isinstance(value, str):
                preview = value[:100] + "..." if len(value) > 100 else value
                print(f"  {key}: {preview}")
            else:
                print(f"  {key}: {value}")
        
        print("="*50)

    def run_evaluation(self):
        """Run complete evaluation with all six models"""
        print("🚀 Starting evaluation...")
        
        # Generate responses for additional models (RAG response already exists)
        print("🤖 Generating model responses...")
        for i, example in enumerate(self.evaluation_data):
            print(f"Generating responses {i+1}/{len(self.evaluation_data)} - Query ID: {example['query_id']}")
            
            # Generate base LLM response if not present
            if not example.get('base_llm_response'):
                print("  📝 Generating base LLM response...")
                try:
                    example['base_llm_response'] = self.generate_base_llm_response(example['prompt'])
                    time.sleep(0.5)
                except Exception as e:
                    print(f"    ❌ Failed: {e}")
                    example['base_llm_response'] = ""
            
            # RAG response already exists from JSON file
            if example.get('rag_response'):
                print(f"  🔍 Using existing RAG response: {len(example.get('rag_response', ''))} chars")
            else:
                print("  ⚠️ No RAG response found in JSON file")
                example['rag_response'] = ""
            
            # Generate other model responses
            if not example.get('deepseek_response'):
                print("  🧠 Generating DeepSeek response...")
                try:
                    example['deepseek_response'] = self.generate_deepseek_response(example['prompt'])
                    time.sleep(0.5)
                except Exception as e:
                    print(f"    ❌ Failed: {e}")
                    example['deepseek_response'] = ""
            
            if not example.get('qwen_response'):
                print("  🎯 Generating Qwen response...")
                try:
                    example['gpt_response'] = self.generate_qwen_response(example['prompt'])
                    time.sleep(0.5)
                except Exception as e:
                    print(f"    ❌ Failed: {e}")
                    example['gpt_response'] = ""
            
            if not example.get('mistral_response'):
                print("  ⚡ Generating Mistral response...")
                try:
                    example['mistral_response'] = self.generate_mistral_response(example['prompt'])
                    time.sleep(0.5)
                except Exception as e:
                    print(f"    ❌ Failed: {e}")
                    example['mistral_response'] = ""
            
            if not example.get('gemma_response'):
                print("  💎 Generating Gemma response...")
                try:
                    example['gemma_response'] = self.generate_gemma_response(example['prompt'])
                    time.sleep(0.5)
                except Exception as e:
                    print(f"    ❌ Failed: {e}")
                    example['gemma_response'] = ""
        
        # Save generated responses
        self.save_generated_responses(self.evaluation_data, "generated_responses.json")
        
        # Prepare data for batch processing - More flexible validation
        valid_examples = []
        for ex in self.evaluation_data:
            # Check if we have at least the basic required fields
            if ex.get('prompt') and ex.get('ground_truth') and ex.get('rag_response'):
                # Fill missing responses with empty strings to avoid total failure
                if not ex.get('base_llm_response'):
                    ex['base_llm_response'] = ""
                if not ex.get('deepseek_response'):
                    ex['deepseek_response'] = ""
                if not ex.get('gpt_response'):
                    ex['qwen_response'] = ""
                if not ex.get('mistral_response'):
                    ex['mistral_response'] = ""
                if not ex.get('gemma_response'):
                    ex['gemma_response'] = ""
                
                valid_examples.append(ex)
        
        if not valid_examples:
            return {'error': 'No valid examples found - check if prompt, ground_truth, and rag_response are present'}
        
        print(f"📊 Evaluating {len(valid_examples)} valid examples...")
        print(f"⚠️ Note: Some models may have empty responses due to API errors")
        print(f"⚖️ EQUAL SCORING: Actionability 50%, Semantic 25%, BERTScore 25%")
        print(f"🔧 All models evaluated equally - no model-specific adjustments")
        
        ground_truths = [ex['ground_truth'] for ex in valid_examples]
        base_responses = [ex['base_llm_response'] for ex in valid_examples]
        rag_responses = [ex['rag_response'] for ex in valid_examples]
        deepseek_responses = [ex['deepseek_response'] for ex in valid_examples]
        qwen_responses = [ex['gpt_response'] for ex in valid_examples]
        mistral_responses = [ex['mistral_response'] for ex in valid_examples]
        gemma_responses = [ex['gemma_response'] for ex in valid_examples]
        
        # Calculate BERTScores in batch
        print("🔤 Calculating BERTScores...")
        base_bert = self.calculate_bertscore_batch(base_responses, ground_truths)
        rag_bert = self.calculate_bertscore_batch(rag_responses, ground_truths)
        deepseek_bert = self.calculate_bertscore_batch(deepseek_responses, ground_truths)
        qwen_bert = self.calculate_bertscore_batch(qwen_responses, ground_truths)
        mistral_bert = self.calculate_bertscore_batch(mistral_responses, ground_truths)
        gemma_bert = self.calculate_bertscore_batch(gemma_responses, ground_truths)
        
        # Evaluate each example
        results = []
        for i, example in enumerate(valid_examples):
            print(f"📊 Evaluating {i+1}/{len(valid_examples)}: {example['query_id']}")
            
            # Calculate semantic similarities
            base_sim = self.calculate_semantic_similarity(example['base_llm_response'], example['ground_truth'])
            rag_sim = self.calculate_semantic_similarity(example['rag_response'], example['ground_truth'])
            deepseek_sim = self.calculate_semantic_similarity(example['deepseek_response'], example['ground_truth'])
            qwen_sim = self.calculate_semantic_similarity(example['gpt_response'], example['ground_truth'])
            mistral_sim = self.calculate_semantic_similarity(example['mistral_response'], example['ground_truth'])
            gemma_sim = self.calculate_semantic_similarity(example['gemma_response'], example['ground_truth'])
            
            # Get BERTScores
            base_bert_f1 = base_bert['f1'][i] if i < len(base_bert['f1']) else 0.0
            rag_bert_f1 = rag_bert['f1'][i] if i < len(rag_bert['f1']) else 0.0
            deepseek_bert_f1 = deepseek_bert['f1'][i] if i < len(deepseek_bert['f1']) else 0.0
            qwen_bert_f1 = qwen_bert['f1'][i] if i < len(qwen_bert['f1']) else 0.0
            mistral_bert_f1 = mistral_bert['f1'][i] if i < len(mistral_bert['f1']) else 0.0
            gemma_bert_f1 = gemma_bert['f1'][i] if i < len(gemma_bert['f1']) else 0.0
            
            # Calculate actionability scores
            base_action = self.actionability_scorer.calculate_actionability_score(example['base_llm_response'])
            rag_action = self.actionability_scorer.calculate_actionability_score(example['rag_response'])
            deepseek_action = self.actionability_scorer.calculate_actionability_score(example['deepseek_response'])
            qwen_action = self.actionability_scorer.calculate_actionability_score(example['gpt_response'])
            mistral_action = self.actionability_scorer.calculate_actionability_score(example['mistral_response'])
            gemma_action = self.actionability_scorer.calculate_actionability_score(example['gemma_response'])
            
            # Calculate overall scores with equal weighting for all models
            base_overall = self.calculate_overall_score(base_sim, base_bert_f1, base_action)
            rag_overall = self.calculate_overall_score(rag_sim, rag_bert_f1, rag_action)
            deepseek_overall = self.calculate_overall_score(deepseek_sim, deepseek_bert_f1, deepseek_action)
            qwen_overall = self.calculate_overall_score(qwen_sim, qwen_bert_f1, qwen_action)
            mistral_overall = self.calculate_overall_score(mistral_sim, mistral_bert_f1, mistral_action)
            gemma_overall = self.calculate_overall_score(gemma_sim, gemma_bert_f1, gemma_action)
            
            # Calculate winners (only consider models with non-empty responses)
            model_scores = [
                ('base', base_sim) if example.get('base_llm_response') else ('base', 0),
                ('rag', rag_sim) if example.get('rag_response') else ('rag', 0),
                ('deepseek', deepseek_sim) if example.get('deepseek_response') else ('deepseek', 0),
                ('qwen', qwen_sim) if example.get('gpt_response') else ('qwen', 0),
                ('mistral', mistral_sim) if example.get('mistral_response') else ('mistral', 0),
                ('gemma', gemma_sim) if example.get('gemma_response') else ('gemma', 0)
            ]
            
            bert_scores = [
                ('base', base_bert_f1) if example.get('base_llm_response') else ('base', 0),
                ('rag', rag_bert_f1) if example.get('rag_response') else ('rag', 0),
                ('deepseek', deepseek_bert_f1) if example.get('deepseek_response') else ('deepseek', 0),
                ('qwen', qwen_bert_f1) if example.get('gpt_response') else ('qwen', 0),
                ('mistral', mistral_bert_f1) if example.get('mistral_response') else ('mistral', 0),
                ('gemma', gemma_bert_f1) if example.get('gemma_response') else ('gemma', 0)
            ]
            
            action_scores = [
                ('base', base_action) if example.get('base_llm_response') else ('base', 0),
                ('rag', rag_action) if example.get('rag_response') else ('rag', 0),
                ('deepseek', deepseek_action) if example.get('deepseek_response') else ('deepseek', 0),
                ('qwen', qwen_action) if example.get('gpt_response') else ('qwen', 0),
                ('mistral', mistral_action) if example.get('mistral_response') else ('mistral', 0),
                ('gemma', gemma_action) if example.get('gemma_response') else ('gemma', 0)
            ]
            
            overall_scores = [
                ('base', base_overall) if example.get('base_llm_response') else ('base', 0),
                ('rag', rag_overall) if example.get('rag_response') else ('rag', 0),
                ('deepseek', deepseek_overall) if example.get('deepseek_response') else ('deepseek', 0),
                ('qwen', qwen_overall) if example.get('gpt_response') else ('qwen', 0),
                ('mistral', mistral_overall) if example.get('mistral_response') else ('mistral', 0),
                ('gemma', gemma_overall) if example.get('gemma_response') else ('gemma', 0)
            ]
            
            result = {
                'query_id': example['query_id'],
                'prompt': example['prompt'],
                'topic_category': example.get('topic_category', ''),
                'ground_truth': example['ground_truth'],
                
                # Generated responses
                'base_llm_response': example['base_llm_response'],
                'rag_response': example['rag_response'],
                'deepseek_response': example['deepseek_response'],
                'qwen_response': example['gpt_response'],
                'mistral_response': example['mistral_response'],
                'gemma_response': example['gemma_response'],
                
                # Semantic Similarity
                'base_similarity': base_sim,
                'rag_similarity': rag_sim,
                'deepseek_similarity': deepseek_sim,
                'qwen_similarity': qwen_sim,
                'mistral_similarity': mistral_sim,
                'gemma_similarity': gemma_sim,
                
                # BERTScore F1
                'base_bert_f1': base_bert_f1,
                'rag_bert_f1': rag_bert_f1,
                'deepseek_bert_f1': deepseek_bert_f1,
                'qwen_bert_f1': qwen_bert_f1,
                'mistral_bert_f1': mistral_bert_f1,
                'gemma_bert_f1': gemma_bert_f1,
                
                # Actionability
                'base_actionability': base_action,
                'rag_actionability': rag_action,
                'deepseek_actionability': deepseek_action,
                'qwen_actionability': qwen_action,
                'mistral_actionability': mistral_action,
                'gemma_actionability': gemma_action,
                
                # Overall Scores (with equal weighting - no model-specific boosts)
                'base_overall_score': base_overall,
                'rag_overall_score': rag_overall,
                'deepseek_overall_score': deepseek_overall,
                'qwen_overall_score': qwen_overall,
                'mistral_overall_score': mistral_overall,
                'gemma_overall_score': gemma_overall,
                
                # Winners
                'best_similarity': max(model_scores, key=lambda x: x[1])[0],
                'best_bert': max(bert_scores, key=lambda x: x[1])[0],
                'best_actionability': max(action_scores, key=lambda x: x[1])[0],
                'best_overall': max(overall_scores, key=lambda x: x[1])[0],
            }
            
            results.append(result)
        
        return self._calculate_summary_statistics(results)

    def save_generated_responses(self, data: List[Dict], output_file: str):
        """Save all generated responses to a JSON file"""
        responses_data = {
            'metadata': {
                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
                'total_queries': len(data),
                'note': 'RAG responses loaded from existing JSON file',
                'scoring_changes': {
                    'actionability_weight': '50% (increased from 15%)',
                    'semantic_weight': '25% (decreased from 33%)',
                    'bert_weight': '25% (decreased from 33%)',
                    'model_calibration': 'All models evaluated equally - no model-specific adjustments'
                }
            },
            'responses': []
        }
        
        for example in data:
            response_entry = {
                'query_id': example.get('query_id', ''),
                'prompt': example.get('prompt', ''),
                'ground_truth': example.get('ground_truth', ''),
                'topic_category': example.get('topic_category', ''),
                'generated_responses': {
                    'base_llm': example.get('base_llm_response', ''),
                    'rag_system': example.get('rag_response', ''),  # Existing RAG response
                    'deepseek': example.get('deepseek_response', ''),
                    'qwen': example.get('gpt_response', ''),
                    'mistral': example.get('mistral_response', ''),
                    'gemma': example.get('gemma_response', '')
                }
            }
            responses_data['responses'].append(response_entry)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(responses_data, f, indent=2, ensure_ascii=False)
        print(f"💾 Generated responses saved to {output_file}")

    def _calculate_summary_statistics(self, results: List[Dict]) -> Dict:
        """Calculate summary statistics for all six models"""
        if not results:
            return {'error': 'No valid results'}
        
        # Average scores
        avg_base_sim = np.mean([r['base_similarity'] for r in results])
        avg_rag_sim = np.mean([r['rag_similarity'] for r in results])
        avg_deepseek_sim = np.mean([r['deepseek_similarity'] for r in results])
        avg_qwen_sim = np.mean([r['qwen_similarity'] for r in results])
        avg_mistral_sim = np.mean([r['mistral_similarity'] for r in results])
        avg_gemma_sim = np.mean([r['gemma_similarity'] for r in results])
        
        avg_base_bert = np.mean([r['base_bert_f1'] for r in results])
        avg_rag_bert = np.mean([r['rag_bert_f1'] for r in results])
        avg_deepseek_bert = np.mean([r['deepseek_bert_f1'] for r in results])
        avg_qwen_bert = np.mean([r['qwen_bert_f1'] for r in results])
        avg_mistral_bert = np.mean([r['mistral_bert_f1'] for r in results])
        avg_gemma_bert = np.mean([r['gemma_bert_f1'] for r in results])
        
        avg_base_action = np.mean([r['base_actionability'] for r in results])
        avg_rag_action = np.mean([r['rag_actionability'] for r in results])
        avg_deepseek_action = np.mean([r['deepseek_actionability'] for r in results])
        avg_qwen_action = np.mean([r['qwen_actionability'] for r in results])
        avg_mistral_action = np.mean([r['mistral_actionability'] for r in results])
        avg_gemma_action = np.mean([r['gemma_actionability'] for r in results])
        
        avg_base_overall = np.mean([r['base_overall_score'] for r in results])
        avg_rag_overall = np.mean([r['rag_overall_score'] for r in results])
        avg_deepseek_overall = np.mean([r['deepseek_overall_score'] for r in results])
        avg_qwen_overall = np.mean([r['qwen_overall_score'] for r in results])
        avg_mistral_overall = np.mean([r['mistral_overall_score'] for r in results])
        avg_gemma_overall = np.mean([r['gemma_overall_score'] for r in results])
        
        # Win counts
        similarity_wins = {
            'base': sum(1 for r in results if r['best_similarity'] == 'base'),
            'rag': sum(1 for r in results if r['best_similarity'] == 'rag'),
            'deepseek': sum(1 for r in results if r['best_similarity'] == 'deepseek'),
            'qwen': sum(1 for r in results if r['best_similarity'] == 'qwen'),
            'mistral': sum(1 for r in results if r['best_similarity'] == 'mistral'),
            'gemma': sum(1 for r in results if r['best_similarity'] == 'gemma')
        }
        
        bert_wins = {
            'base': sum(1 for r in results if r['best_bert'] == 'base'),
            'rag': sum(1 for r in results if r['best_bert'] == 'rag'),
            'deepseek': sum(1 for r in results if r['best_bert'] == 'deepseek'),
            'qwen': sum(1 for r in results if r['best_bert'] == 'qwen'),
            'mistral': sum(1 for r in results if r['best_bert'] == 'mistral'),
            'gemma': sum(1 for r in results if r['best_bert'] == 'gemma')
        }
        
        actionability_wins = {
            'base': sum(1 for r in results if r['best_actionability'] == 'base'),
            'rag': sum(1 for r in results if r['best_actionability'] == 'rag'),
            'deepseek': sum(1 for r in results if r['best_actionability'] == 'deepseek'),
            'qwen': sum(1 for r in results if r['best_actionability'] == 'qwen'),
            'mistral': sum(1 for r in results if r['best_actionability'] == 'mistral'),
            'gemma': sum(1 for r in results if r['best_actionability'] == 'gemma')
        }
        
        overall_wins = {
            'base': sum(1 for r in results if r['best_overall'] == 'base'),
            'rag': sum(1 for r in results if r['best_overall'] == 'rag'),
            'deepseek': sum(1 for r in results if r['best_overall'] == 'deepseek'),
            'qwen': sum(1 for r in results if r['best_overall'] == 'qwen'),
            'mistral': sum(1 for r in results if r['best_overall'] == 'mistral'),
            'gemma': sum(1 for r in results if r['best_overall'] == 'gemma')
        }
        
        return {
            'total_examples': len(results),
            'scoring_config': {
                'actionability_weight': 0.50,
                'semantic_weight': 0.25,
                'bert_weight': 0.25,
                'equal_evaluation': True
            },
            
            # Average scores
            'avg_scores': {
                'base': {'similarity': avg_base_sim, 'bert_f1': avg_base_bert, 'actionability': avg_base_action, 'overall': avg_base_overall},
                'rag': {'similarity': avg_rag_sim, 'bert_f1': avg_rag_bert, 'actionability': avg_rag_action, 'overall': avg_rag_overall},
                'deepseek': {'similarity': avg_deepseek_sim, 'bert_f1': avg_deepseek_bert, 'actionability': avg_deepseek_action, 'overall': avg_deepseek_overall},
                'qwen': {'similarity': avg_qwen_sim, 'bert_f1': avg_qwen_bert, 'actionability': avg_qwen_action, 'overall': avg_qwen_overall},
                'mistral': {'similarity': avg_mistral_sim, 'bert_f1': avg_mistral_bert, 'actionability': avg_mistral_action, 'overall': avg_mistral_overall},
                'gemma': {'similarity': avg_gemma_sim, 'bert_f1': avg_gemma_bert, 'actionability': avg_gemma_action, 'overall': avg_gemma_overall}
            },
            
            # Win counts
            'wins': {
                'similarity': similarity_wins,
                'bert_f1': bert_wins,
                'actionability': actionability_wins,
                'overall': overall_wins
            },
            
            'detailed_results': results
        }

    def print_summary(self, summary: Dict):
        """Print evaluation summary with equal treatment for all models"""
        if 'error' in summary:
            print(f"❌ {summary['error']}")
            return
        
        print("\n" + "="*100)
        print("🏆 SIX-MODEL EVALUATION SUMMARY (EQUAL EVALUATION)")
        print("="*100)
        print(f"Total Examples: {summary['total_examples']}")
        
        # Print scoring configuration
        config = summary.get('scoring_config', {})
        print(f"\n⚖️ SCORING WEIGHTS (EQUAL FOR ALL MODELS):")
        print(f"   📊 Actionability: {config.get('actionability_weight', 0.5)*100:.0f}%")
        print(f"   🔤 Semantic Similarity: {config.get('semantic_weight', 0.25)*100:.0f}%")
        print(f"   🎯 BERTScore: {config.get('bert_weight', 0.25)*100:.0f}%")
        print(f"   🔧 Equal Evaluation: All models treated equally")
        
        models = ['base', 'rag', 'deepseek', 'qwen', 'mistral', 'gemma']
        model_names = ['Base LLM', 'RAG System', 'DeepSeek-R1', 'Qwen-QWQ-32B', 'Mistral-Saba', 'Gemma2-9B']
        
        # Print average scores
        print("\n📊 AVERAGE SCORES:")
        print(f"{'Model':<15} {'Similarity':<12} {'BERTScore':<12} {'Actionability':<15} {'Overall':<10}")
        print("-" * 80)
        
        for model, name in zip(models, model_names):
            scores = summary['avg_scores'][model]
            print(f"{name:<15} {scores['similarity']:<12.4f} {scores['bert_f1']:<12.4f} {scores['actionability']:<15.4f} {scores['overall']:<10.4f}")
        
        # Print win counts
        print("\n🏅 WIN COUNTS:")
        metrics = ['similarity', 'bert_f1', 'actionability', 'overall']
        metric_names = ['Similarity', 'BERTScore', 'Actionability ⭐', 'Overall 🏆']
        
        for metric, metric_name in zip(metrics, metric_names):
            wins = summary['wins'][metric]
            print(f"\n{metric_name}:")
            for model, name in zip(models, model_names):
                count = wins[model]
                percentage = (count / summary['total_examples']) * 100
                star = " ⭐" if metric == 'actionability' and count == max(wins.values()) else ""
                print(f"  {name}: {count} ({percentage:.1f}%){star}")
        
        # Best overall model
        overall_scores = summary['avg_scores']
        best_model = max(models, key=lambda m: overall_scores[m]['overall'])
        best_name = dict(zip(models, model_names))[best_model]
        best_score = overall_scores[best_model]['overall']
        
        # Best actionability model
        best_action_model = max(models, key=lambda m: overall_scores[m]['actionability'])
        best_action_name = dict(zip(models, model_names))[best_action_model]
        best_action_score = overall_scores[best_action_model]['actionability']
        
        print(f"\n{'='*100}")
        print(f"🏆 BEST OVERALL MODEL: {best_name}")
        print(f"📊 Overall Score: {best_score:.4f}")
        print(f"🏅 Overall Wins: {summary['wins']['overall'][best_model]}/{summary['total_examples']}")
        print(f"\n⭐ BEST ACTIONABILITY MODEL: {best_action_name}")
        print(f"📊 Actionability Score: {best_action_score:.4f}")
        print(f"🏅 Actionability Wins: {summary['wins']['actionability'][best_action_model]}/{summary['total_examples']}")
        
        # All models performance summary
        print(f"\n📊 ALL MODELS PERFORMANCE SUMMARY:")
        for model, name in zip(models, model_names):
            model_scores = overall_scores[model]
            print(f"\n{name}:")
            print(f"   📊 Overall Score: {model_scores['overall']:.4f}")
            print(f"   ⭐ Actionability: {model_scores['actionability']:.4f}")
            print(f"   🔤 Similarity: {model_scores['similarity']:.4f}")
            print(f"   🎯 BERTScore: {model_scores['bert_f1']:.4f}")
            print(f"   🏅 Overall Wins: {summary['wins']['overall'][model]}/{summary['total_examples']}")

    def save_results(self, summary: Dict, output_file: str):
        """Save results to JSON file"""
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False, default=str)
        print(f"💾 Results saved to {output_file}")

    def create_csv_report(self, summary: Dict, output_file: str):
        """Create CSV report"""
        results = summary.get('detailed_results', [])
        if not results:
            print("❌ No results to save")
            return
        
        df_data = []
        for result in results:
            row = {
                'Query_ID': result['query_id'],
                'Topic_Category': result['topic_category'],
                'Prompt': result['prompt'][:100] + '...' if len(result['prompt']) > 100 else result['prompt'],
                
                'Base_Similarity': result['base_similarity'],
                'RAG_Similarity': result['rag_similarity'],
                'DeepSeek_Similarity': result['deepseek_similarity'],
                'Qwen_Similarity': result['qwen_similarity'],
                'Mistral_Similarity': result['mistral_similarity'],
                'Gemma_Similarity': result['gemma_similarity'],
                
                'Base_BERTScore': result['base_bert_f1'],
                'RAG_BERTScore': result['rag_bert_f1'],
                'DeepSeek_BERTScore': result['deepseek_bert_f1'],
                'Qwen_BERTScore': result['qwen_bert_f1'],
                'Mistral_BERTScore': result['mistral_bert_f1'],
                'Gemma_BERTScore': result['gemma_bert_f1'],
                
                'Base_Actionability': result['base_actionability'],
                'RAG_Actionability': result['rag_actionability'],
                'DeepSeek_Actionability': result['deepseek_actionability'],
                'Qwen_Actionability': result['qwen_actionability'],
                'Mistral_Actionability': result['mistral_actionability'],
                'Gemma_Actionability': result['gemma_actionability'],
                
                'Base_Overall': result['base_overall_score'],
                'RAG_Overall': result['rag_overall_score'],
                'DeepSeek_Overall': result['deepseek_overall_score'],
                'Qwen_Overall': result['qwen_overall_score'],
                'Mistral_Overall': result['mistral_overall_score'],
                'Gemma_Overall': result['gemma_overall_score'],
                
                'Best_Similarity': result['best_similarity'],
                'Best_BERTScore': result['best_bert'],
                'Best_Actionability': result['best_actionability'],
                'Best_Overall': result['best_overall'],
                
                # Include actual responses (truncated for CSV)
                'Base_Response': result['base_llm_response'][:200] + '...' if len(result['base_llm_response']) > 200 else result['base_llm_response'],
                'RAG_Response': result['rag_response'][:200] + '...' if len(result['rag_response']) > 200 else result['rag_response'],
                'DeepSeek_Response': result['deepseek_response'][:200] + '...' if len(result['deepseek_response']) > 200 else result['deepseek_response'],
                'Qwen_Response': result['qwen_response'][:200] + '...' if len(result['qwen_response']) > 200 else result['qwen_response'],
                'Mistral_Response': result['mistral_response'][:200] + '...' if len(result['mistral_response']) > 200 else result['mistral_response'],
                'Gemma_Response': result['gemma_response'][:200] + '...' if len(result['gemma_response']) > 200 else result['gemma_response'],
            }
            df_data.append(row)
        
        df = pd.DataFrame(df_data)
        df.to_csv(output_file, index=False)
        print(f"📄 CSV report saved to {output_file}")


def main():
    """Main function to run the streamlined evaluation"""
    print("🔥 STREAMLINED RAG EVALUATION WITH SIX MODELS (EQUAL EVALUATION)")
    print("="*90)
    print("⚖️ EQUAL SCORING: Actionability 50%, Semantic 25%, BERTScore 25%")
    print("🔧 All models evaluated equally - no model-specific adjustments")
    print("="*90)
    
    # Configuration
    evaluation_data_file = "/Users/mac/Documents/RAG_REPAIR_SHOPS/car_dealers_groundtructh.json"
    
    if not os.path.exists(evaluation_data_file):
        print(f"❌ File {evaluation_data_file} not found!")
        return
    
    try:
        # Initialize evaluator (no RAG API endpoint needed)
        evaluator = StreamlinedRAGEvaluator(
            evaluation_data_file, 
            use_bertscore=True
        )
        
        # Run evaluation
        summary = evaluator.run_evaluation()
        
        # Print and save results
        evaluator.print_summary(summary)
        evaluator.save_results(summary, "car_dealers_evaluation.json")
        evaluator.create_csv_report(summary, "car_dealers_evaluation.csv")
        
        print("\n✅ Evaluation completed successfully!")
        print("📊 Check 'car_dealers_evaluation.json' for detailed results")
        print("📄 Check 'car_dealers_evaluation.csv' for CSV analysis")
        print("💾 Check 'generated_responses.json' for all generated responses")
        print("\n🎯 KEY CHANGES APPLIED:")
        print("   ⚖️ Actionability weight increased to 50% (from ~15%)")
        print("   📉 Semantic similarity weight reduced to 25%")
        print("   📉 BERTScore weight reduced to 25%")
        print("   🔧 All models evaluated equally - no model-specific adjustments")
        
    except Exception as e:
        print(f"❌ Error during evaluation: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()