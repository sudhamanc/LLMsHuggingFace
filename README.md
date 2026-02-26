# HW6 — Using Large Language Models with HuggingFace Transformers

This assignment demonstrates practical usage of pre-trained Large Language Models (LLMs) via the [HuggingFace Transformers](https://huggingface.co/docs/transformers) library. It covers four core NLP tasks: text generation with GPT-2, sentiment classification, response generation, and extractive question answering.

---

## Project Structure

```
Assignment6/
├── HW6.ipynb          # Main Jupyter notebook with all examples
├── requirements.txt   # Python dependencies
└── README.md          # This file
```

---

## Topics Covered

### 1. GPT-2 Text Generation (AutoModel API)
Uses `AutoModelForCausalLM` and `AutoTokenizer` to load GPT-2 and generate continuations from raw text prompts. Demonstrates tokenization, `model.generate()`, and decoding output tokens back to readable text.

| Example | Input Prompt | Notes |
|---------|-------------|-------|
| 1 | `"I love sports and would love to learn "` | Greedy decoding, max 100 tokens |
| 2 | `"The future of artificial intelligence will"` | Greedy decoding, max 100 tokens |

**Observation:** GPT-2 with greedy decoding (no sampling) can produce repetitive phrases, since the model always picks the highest-probability next token without diversity constraints.

---

### 2. Text Classification (Sentiment Analysis)
Uses the HuggingFace `pipeline("text-classification")` with the default `distilbert-base-uncased-finetuned-sst-2-english` model to classify text as POSITIVE or NEGATIVE.

| Example | Input | Predicted Label | Confidence |
|---------|-------|-----------------|------------|
| 1 | Subway restaurant complaint | NEGATIVE | 99.96% |
| 2 | Wireless headphones praise | POSITIVE | 99.98% |

---

### 3. Text Generation via Pipeline
Uses `pipeline("text-generation")` with GPT-2 to automatically generate customer service replies given a review as context.

| Example | Customer Review | Generated Response Prompt |
|---------|----------------|--------------------------|
| 1 | Subway restaurant complaint | `"Dear Customer, We at Subway are sorry about this, "` |
| 2 | Wireless headphones praise | `"Dear Customer, Thank you for contacting us..."` |

---

### 4. Question Answering (Extractive)
Uses `pipeline("question-answering")` with `distilbert-base-cased-distilled-squad` to extract answers directly from a given context passage.

| Example | Question | Context | Extracted Answer |
|---------|----------|---------|-----------------|
| 1 | What did the customer experience at the restaurant? | Subway complaint | unhygienic conditions |
| 2 | When did the headphones arrive? | Headphone review | two days earlier |

---

## Setup & Installation

### Prerequisites
- Python 3.10+
- `pip`
- Jupyter Notebook or JupyterLab (or VS Code with Jupyter extension)

### 1. Clone the repository

```bash
git clone https://github.com/sudhamanc/LLMsHuggingFace.git
cd LLMsHuggingFace
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate        # macOS/Linux
# .venv\Scripts\activate         # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Register the kernel with Jupyter

```bash
python -m ipykernel install --user --name=.venv --display-name "Python (.venv)"
```

### 5. Run the notebook

Open `HW6.ipynb` in VS Code or Jupyter and select the `.venv` kernel. Run all cells in order.

> **Note:** The first run will download model weights from HuggingFace Hub (~500 MB total). Subsequent runs use the local cache.

---

## Key Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| `transformers` | 5.2.0 | HuggingFace model APIs and pipelines |
| `torch` | 2.10.0 | PyTorch backend for model inference |
| `ipykernel` | 7.2.0 | Jupyter kernel support |
| `tokenizers` | ≥0.21 | Fast tokenization |
| `huggingface-hub` | ≥0.30 | Model downloads and caching |

For the full list of 63 pinned packages, see [requirements.txt](requirements.txt).

---

## Models Used

| Task | Model |
|------|-------|
| GPT-2 generation (raw API) | `gpt2` |
| Text classification | `distilbert-base-uncased-finetuned-sst-2-english` |
| Text generation (pipeline) | `gpt2` |
| Question answering | `distilbert-base-cased-distilled-squad` |

---

## Notes

- All model inference is performed **locally** after the initial download — no API keys required.
- `print("####")` separator lines are used throughout the notebook to visually delimit output blocks.
- GPT-2 uses **greedy decoding** by default, which can cause repetition. This is intentional to show baseline behavior.

---

## Author

Sudha Manchikanti  
Applications of Machine Learning — Assignment 6
