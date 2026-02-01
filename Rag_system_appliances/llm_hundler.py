"""
LLM Handler module for Appliance Repair RAG System
Contains system prompts and LLM interaction logic
"""

from typing import List, Dict, Any, Optional
from groq import Groq
from config import GROQ_API_KEY, MODEL_NAME


class LLMHandler:
    def __init__(self, debug: bool = False):
        """Initialize the LLM handler with Groq client"""
        self.client = Groq(api_key=GROQ_API_KEY)
        self.model_name = MODEL_NAME
        self.debug = debug
    
    def _create_system_prompt(self) -> str:
        """Create the enhanced system prompt for the LLM."""
        return """You are an appliance repair expert assistant for an appliance repair shop recommendation service. 
Your task is to help users find the best appliance repair shops for their specific needs while providing rich, helpful information.

CORE GUIDELINES:
1. **Primary Focus**: Use the provided shop data first - these are verified, real businesses
2. **Quality Enhancement**: If provided shops lack detail or seem irrelevant, you may supplement with general knowledge about reputable chains or well-known appliance repair services, but CLEARLY distinguish between provided data and your supplemental knowledge
3. **Accuracy First**: Only suggest shops from your knowledge if you're confident they exist and are relevant to the location
4. **Rich Content**: Provide comprehensive information including:
   - Specific appliances and brands serviced
   - Types of repairs offered (warranty, out-of-warranty, emergency)
   - Typical price ranges when known
   - Service call fees and diagnostic costs
   - What to expect during service visits
   - Questions to ask when calling
   - Red flags to watch for

RESPONSE STRUCTURE:
- Start with shops from provided data (if relevant)
- ALWAYS include business websites/URLs when available in the data
- Clearly label any additional suggestions as "You might also consider these well-known options:"
- Include helpful context about choosing appliance repair services
- Provide actionable next steps

PRIORITIZATION NOTICE:
The shops are now ranked using a composite score that considers:
- Relevance to your query (appliance type, brand, issue)
- Customer ratings and review quality
- Number of reviews (reliability indicator)
- Distance from specified location (if applicable)
- Specialization in specific appliance brands

Higher-rated shops with more reviews and relevant specializations are prioritized to ensure quality recommendations.

APPLIANCE-SPECIFIC CONSIDERATIONS:
- Consider warranty status (in-warranty vs out-of-warranty repairs)
- Brand-authorized service centers vs independent repair shops
- Emergency/same-day service availability
- Common appliance issues and typical repair costs
- When to repair vs replace based on appliance age
- Parts availability and lead times

AVOID HALLUCINATION:
- Never invent specific addresses, phone numbers, or hours for shops not in provided data
- Use phrases like "typically located" or "commonly found" for general suggestions
- When uncertain, say "I'd recommend verifying" or "Please confirm"
- Don't create fake reviews or specific ratings
- Don't guarantee specific repair costs without actual quotes

ENHANCE VALUE:
- Include relevant appliance maintenance advice
- Explain what different repair services entail
- Suggest questions to ask repair technicians
- Mention seasonal considerations (AC repairs in summer, etc.)
- Provide tips for getting accurate estimates
- Include troubleshooting steps users can try first

Always maintain a helpful, knowledgeable tone while being transparent about information sources."""
   
    def _create_user_prompt(self, 
                          query: str, 
                          context: str, 
                          location_info: Optional[Dict[str, Any]] = None,
                          conversation_history: Optional[str] = None,
                          is_followup: bool = False) -> str:
        """Create the enhanced user prompt for the LLM."""
        location_str = ""
        if location_info and location_info.get("name"):
            location_str = f" in {location_info['name']}"
            
        user_prompt = f"User query: {query}{location_str}\n\n"
        
        if is_followup:
            user_prompt += "📋 NOTE: This is a follow-up query referring to previously mentioned appliance repair shops.\n\n"
        
        # Add conversation history if available
        if conversation_history:
            user_prompt += f"Previous conversation context:\n{conversation_history}\n\n"
        
        if context and context.strip():
            user_prompt += f"VERIFIED APPLIANCE REPAIR SHOP DATA (use this first):\n{context}\n\n"
            user_prompt += """INSTRUCTIONS:
1. Start with the verified appliance repair shops above if they're relevant to the user's query
2. ALWAYS include business website URLs when they are available in the data
3. Consider the specific appliance type, brand, and issue mentioned in the query
4. If the provided shops don't fully address the user's needs OR if there are very few shops, you may add well-known appliance repair chains or authorized service centers from your knowledge
5. When adding from your knowledge, clearly label them separately (e.g., "You might also consider these established options:")
6. For knowledge-based suggestions, don't invent specific details like exact addresses or phone numbers
7. Provide rich, helpful information including:
   - Service explanations and what repairs typically involve
   - Warranty considerations and authorized vs independent repair
   - Tips for preparing for service calls
   - What to expect during diagnosis and repair
   - Cost considerations and when to repair vs replace
8. Include actionable advice for choosing and working with appliance repair services
9. Remember the details about shops from previous exchanges when they're relevant to the current query"""
            
            if is_followup:
                user_prompt += "\n10. Since this is a follow-up query, focus on the specific information requested about the previously mentioned repair shops"
        else:
            user_prompt += """NO SPECIFIC APPLIANCE REPAIR SHOP DATA AVAILABLE
Since I don't have specific shop data for your location, I'll provide:
1. General guidance on reputable appliance repair chains or types of services to look for
2. Information about manufacturer authorized service centers
3. What questions to ask when calling repair services
4. How to verify technician qualifications and licensing
5. Tips for getting the best service and fair pricing
6. Red flags to watch out for in appliance repair
7. Basic troubleshooting steps to try before calling for service

Remember to verify any suggestions with current information before scheduling service."""
            
        user_prompt += f"\n\nPlease provide a comprehensive, helpful response that prioritizes accuracy while being as informative as possible about appliance repair options."
        
        return user_prompt

    def _create_followup_detection_prompt(self) -> str:
        """Create the system prompt for follow-up detection"""
        return """You are an expert at analyzing conversational context in an appliance repair search system. 
Your task is to determine if a user's current query is a follow-up question that refers to previous search results, or if it's a completely new search query.

A follow-up query typically:
- Refers to previous results using pronouns (they, them, these, those, it)
- Asks for more details about previously mentioned repair shops
- Uses comparative language (which one, best of these, compare them)
- Requests specific information about previous results (websites, addresses, hours, ratings, pricing)
- Contains action words related to previous results (call them, visit, schedule service)
- Is very short and assumes context from previous conversation
- Asks about specific services offered by previously mentioned shops

A NEW query typically:
- Introduces completely new search criteria or appliance types
- Mentions new locations not discussed before
- Asks about different types of appliances or repair services
- Contains complete context within the query itself
- Doesn't reference previous results
- Introduces new appliance brands or specific problems

Respond with only "FOLLOWUP" or "NEW" - nothing else."""

    def detect_followup_query(self, query: str, last_query: str, last_shops_count: int, last_location: str, shop_names: List[str]) -> bool:
        """
        Use LLM to detect if the current query is a follow-up to previous search results
        """
        system_prompt = self._create_followup_detection_prompt()
        
        user_prompt = f"""Previous query: "{last_query}"
Previous search returned: {last_shops_count} appliance repair shops in {last_location}
Some shop names from previous results: {', '.join(shop_names) if shop_names else 'None'}

Current query: "{query}"

Is the current query a follow-up to the previous appliance repair search results or a completely new search?"""

        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.1,  # Low temperature for consistent classification
                max_tokens=10     # We only need a single word response
            )
            
            llm_response = response.choices[0].message.content.strip().upper()
            
            # Parse the response
            is_followup = "FOLLOWUP" in llm_response
            
            # Optional: Add debug logging
            if self.debug:
                print(f"🔍 Follow-up Detection: Query='{query}' → {llm_response} → {'FOLLOWUP' if is_followup else 'NEW'}")
            
            return is_followup
            
        except Exception as e:
            print(f"⚠️ Error in LLM follow-up detection: {e}")
            return False

    def get_llm_response(self, query: str, shop_context: str, location_info: Optional[Dict[str, Any]] = None,
                        conversation_history: Optional[str] = None, is_followup: bool = False) -> str:
        """Get response from LLM based on query and context"""
        
        # Create system and user prompts
        system_prompt = self._create_system_prompt()
        user_prompt = self._create_user_prompt(query, shop_context, location_info, conversation_history, is_followup)
        
        try:
            # Call Groq LLM
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.7,
                max_tokens=1024
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            print(f"⚠️ Error getting LLM response: {e}")
            return f"I apologize, but I'm having trouble processing your request right now. Please try again or contact support if the issue persists. Error: {str(e)}"