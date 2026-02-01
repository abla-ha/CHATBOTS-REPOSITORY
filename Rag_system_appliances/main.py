"""
Main entry point for AutoRepair RAG System
"""
import os
from auto_repair_rag import AutoRepairRAG

def main():
    """Main function to run the RAG system"""
    # Initialize the system
    data_file = "/Users/mac/Documents/Data-Yelp/auto_repair_rag/data/merged_canada_appliances_repair.json"  # Update with your data file path
    
    if not os.path.exists(data_file):
        print(f"Error: Data file '{data_file}' not found.")
        return
    
    print("🔧 Initializing AutoRepair RAG System...")
    rag = AutoRepairRAG(data_file, debug=True)
    
    print("\nAppliances repair  Shop Finder")
    print("Ask me about appliances and repair shops in Canadian cities!")
    print("Type 'quit' to exit, 'clear' to clear history, 'save' to save conversation")
    print("-" * 60)
    
    while True:
        try:
            query = input("\n🔍 Enter your query: ").strip()
            
            if query.lower() in ['quit', 'exit', 'q']:
                print("Goodbye! 👋")
                break
            elif query.lower() == 'clear':
                rag.clear_conversation_history()
                continue
            elif query.lower().startswith('save'):
                filename = f"conversation_history_{hash(str(rag.conversation_history))}.json"
                rag.save_conversation_history(filename)
                continue
            elif not query:
                continue
            
            print(f"\n💬 Query [Context: {len(rag.current_context.get('last_shops', []))} shops]: {query}")
            
            # Process the query
            results = rag.process_query(query, top_k=5, max_distance_km=50)
            
            if results:
                # Display results
                rag.display_results(results, query)
                
                # Get LLM response
                print("\n🤖 AI Assistant Response:")
                print("-" * 40)
                llm_response = rag.ask_llm(query, results)
                print(llm_response)
            else:
                print("❌ No repair shops found for your query.")
                # Still ask LLM for general advice
                print("\n🤖 AI Assistant Response:")
                print("-" * 40)
                llm_response = rag.ask_llm(query, [])
                print(llm_response)
                
        except KeyboardInterrupt:
            print("\n\n⚠️  Interrupted by user. Type 'quit' to exit gracefully.")
            continue
        except Exception as e:
            print(f"\n❌ An error occurred: {str(e)}")
            print("Please try again or type 'quit' to exit.")
            continue

def run_batch_queries():
    """
    Optional function to run predefined batch queries for testing
    """
    data_file = "/Users/mac/Documents/Data-Yelp/auto_repair_rag/data/merged_canada_auto_repair.json"
    
    if not os.path.exists(data_file):
        print(f"Error: Data file '{data_file}' not found.")
        return
    
    print("🔧 Running Batch Query Tests...")
    rag = AutoRepairRAG(data_file, debug=True)
    
    # Sample test queries
    test_queries = [
        "Find tire shops in Toronto",
        "What are their websites?",
        "Oil change services in Vancouver",
        "Show me brake repair shops in Calgary",
        "Which ones have the best ratings?",
        "Auto body shops in Montreal"
    ]
    
    print("\n🧪 Running Test Queries:")
    print("=" * 50)
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n[Test {i}] Query: {query}")
        print("-" * 30)
        
        try:
            results = rag.process_query(query, top_k=3)
            
            if results:
                # Show top results
                for j, result in enumerate(results[:2], 1):
                    shop = result["shop"]
                    print(f"{j}. {shop.get('name', 'Unknown')} - Rating: {shop.get('rating', 'N/A')}")
                
                # Get LLM response
                llm_response = rag.ask_llm(query, results)
                print(f"\nAI Response: {llm_response[:200]}...")
            else:
                print("No results found.")
                
        except Exception as e:
            print(f"Error processing query: {e}")
        
        print("\n" + "="*50)

def interactive_demo():
    """
    Interactive demo with guided examples
    """
    data_file = "/Users/mac/Documents/Data-Yelp/auto_repair_rag/data/merged_canada_auto_repair.json"
    
    if not os.path.exists(data_file):
        print(f"Error: Data file '{data_file}' not found.")
        return
    
    print("🔧 AutoRepair RAG System - Interactive Demo")
    print("=" * 50)
    
    rag = AutoRepairRAG(data_file, debug=False)
    
    demo_queries = [
        {
            "query": "Find brake repair shops in Toronto",
            "description": "Initial search for brake repair in Toronto"
        },
        {
            "query": "What are their phone numbers?",
            "description": "Follow-up query asking for contact information"
        },
        {
            "query": "Which one has the best rating?",
            "description": "Follow-up asking for quality comparison"
        }
    ]
    
    print("\n🎯 Demo Scenario: Finding brake repair shops in Toronto")
    print("We'll demonstrate the system's ability to handle follow-up queries\n")
    
    for i, demo in enumerate(demo_queries, 1):
        print(f"Step {i}: {demo['description']}")
        print(f"Query: '{demo['query']}'")
        input("Press Enter to continue...")
        
        results = rag.process_query(demo['query'], top_k=3)
        
        if results:
            rag.display_results(results, demo['query'])
            print("\n🤖 AI Response:")
            print("-" * 30)
            response = rag.ask_llm(demo['query'], results)
            print(response)
        else:
            print("No results found.")
        
        print("\n" + "="*60 + "\n")
    
    print("✅ Demo completed! The system successfully handled:")
    print("  • Initial location-based search")
    print("  • Follow-up questions using context")
    print("  • Rating-based comparisons")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        if sys.argv[1] == "batch":
            run_batch_queries()
        elif sys.argv[1] == "demo":
            interactive_demo()
        else:
            print("Usage: python main.py [batch|demo]")
            print("  batch - Run predefined test queries")
            print("  demo  - Run interactive demonstration")
            print("  (no args) - Run interactive mode")
    else:
        main()