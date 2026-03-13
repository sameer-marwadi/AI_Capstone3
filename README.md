I_Capstone_2
This folder contains a full, portfolio-ready AI project used for BERT Based Text Summariation 
Contents
Option 1)summarization_poc.py, streamlit_app.py - the actual code
Option 2) Streamlit Frontend

CRISP-DM structure
 Implements:
1) Dataset exploration + preprocessing
2) BERT-based encoder-decoder summarization (free Hugging Face models)
3) Autoregressive GPT-2 summarization fine-tuning (prompted with TL;DR)
4) Optional: ChatGPT-style baseline via OpenAI Responses API (inference only)
5) Evaluation with ROUGE + qualitative inspection + plots + report artifacts

References:
- SAMSum dataset: https://huggingface.co/datasets/knkarthick/samsum
- EncoderDecoderModel docs: https://huggingface.co/docs/transformers/en/model_doc/encoder-decoder
- Hugging Face evaluate ROUGE: https://huggingface.co/docs/evaluate/en/package_reference/loading_methods
- OpenAI Responses API: https://platform.openai.com/docs/api-reference/responses/create


requirements.txt – Suggested Python dependencies.

ACME Dialogue Summarization POC (SAMSum) — How to Run

Folder contents
- summarization_poc.py     : training + evaluation script (BERT2BERT and/or GPT-2)
- streamlit_app.py         : minimal chat UI mock (loads a HF model and generates summaries)
- requirements.txt         : suggested Python deps

1) Create environment (recommended)
   python -m venv .venv
   # macOS/Linux
   source .venv/bin/activate
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1

2) Install dependencies
   pip install -U pip
   pip install -r requirements.txt

3) Run training/evaluation POC (choose one)

   A) BERT2BERT (fast POC)
      python summarization_poc.py --run_bert2bert --train_size 1000 --val_size 200 --epochs 1 --max_train_steps 400

   B) GPT-2 TL;DR (autoregressive)
      python summarization_poc.py --run_gpt2 --train_size 1000 --val_size 200 --epochs 1 --max_train_steps 400

   Outputs will be written under:
     outputs/
       exploration/ (dataset stats/examples)
       bert2bert/ or gpt2/ (results.json, qualitative_samples.csv, plots/)
       reports/ (POC_summary.md, slide_outline.json)

4) (Optional) OpenAI baseline (inference only)
   pip install -U openai
   export OPENAI_API_KEY="YOUR_KEY"
   python summarization_poc.py --run_openai_baseline --train_size 500 --val_size 200

5) Run the Streamlit demo (chat UI mockup)
   streamlit run streamlit_app.py

Notes / troubleshooting
- First run will download models + dataset from Hugging Face and may take a bit.
- If you run out of memory, lower:
    --batch_size (e.g., 2)
    --max_input_len (e.g., 192)
    --train_size / --max_train_steps
- If using GPU, install the right PyTorch build for your CUDA version.
