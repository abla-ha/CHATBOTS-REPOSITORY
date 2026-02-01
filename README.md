# RAG System — Canadian Repair & Dealers (Auto / Appliances)

A Retrieval-Augmented Generation (RAG) project that indexes local business data (auto repair, car dealers, appliances) and evaluates multiple LLMs with an emphasis on actionability.

## Repo overview
- Data: JSON datasets under root and `Collected-Data/` and `Rag_*` folders.
- Key evaluators:
  - `Collected-Data/final_rag_evaluation.py` — streamlined six-model evaluator (actionability-focused).
  - `Collected-Data/final_rag_evaluation.py` includes `ActionabilityScorer`, `StreamlinedRAGEvaluator`.
- RAG implementations:
  - `Rag_system_appliances/`, `Rag_System_car_repair/`, `Rag_System_car_dealers/` — each contains `auto_repair_rag.py`, `llm_hundler.py`, `utils.py`, `scoring.py`, `main.py`.

## Quick start
1. Create & activate venv (macOS):
   ```
   python -m venv .venv
   source .venv/bin/activate
   ```
2. Install dependencies:
   ```
   pip install -r requirements.txt
   # or:
   pip install sentence-transformers numpy pandas scikit-learn requests groq faiss-cpu
   ```
   Optional: `pip install bert-score selenium` for full evaluation features.
3. Configure keys/models in each `config.py` (Groq API key / model names).
4. Run evaluator (edit path in script if needed):
   ```
   python Collected-Data/final_rag_evaluation.py
   ```

## Evaluation notes
- The evaluator expects an evaluation JSON (see `evaluation_data_file` variable). It uses existing RAG responses if present and will generate other model responses via the configured Groq client.
- Actionability scoring may use Selenium (ChromeDriver required) or fall back to requests-based URL verification.
- BERTScore is optional — the script detects availability.

## Outputs
- Generated responses saved to `generated_responses.json`.
- Summary saved to `car_dealers_evaluation.json` and CSV report `car_dealers_evaluation.csv` (paths configurable in script).

## Troubleshooting
- Selenium: install matching ChromeDriver and ensure Chrome is installed, or initialize evaluator with Selenium disabled.
- FAISS: use platform-appropriate wheel (`faiss-cpu` or `faiss-cuda`).
- API keys: set Groq/OpenAI-like keys in config files before running model calls.

## Contributing
- Add tests for indexing, scoring, and evaluator logic.
- Keep utilities consistent across RAG variants.
