# 🏥 Medical Q&A RAG System

A Retrieval-Augmented Generation (RAG) system for medical question answering, powered by the MIMIC-IV dataset, BioBERT embeddings, and FLAN-T5 language model.

## 🌟 Features

- **Medical Knowledge Base**: Built on MIMIC-IV clinical dataset with 500+ documents
- **Semantic Retrieval**: BioBERT embeddings for domain-specific medical text understanding
- **Answer Generation**: FLAN-T5-base model for generating accurate, context-aware responses
- **Interactive Interface**: Gradio web UI for easy querying
- **Source Attribution**: Displays retrieved documents supporting each answer

## 🚀 Quick Start

### Option 1: Run on HuggingFace Spaces (Recommended)

1. Visit the [HuggingFace Space](https://huggingface.co/spaces/AsadAnalyst/RAG-Diagnostic-Reasoning)
2. Enter your medical question
3. Get instant answers with source documents

### Option 2: Run Locally

```bash
# Clone the repository
git clone https://github.com/AsadAnalyst/RAG-for-Diagnostic-Reasoning.git
cd RAG-for-Diagnostic-Reasoning

# Install dependencies
pip install -r requirements.txt

# Run the Gradio app
python app.py
```

### Option 3: Train from Scratch (Google Colab)

1. Upload `Medical_Q_A_RAG.ipynb` to Google Colab
2. Upload MIMIC-IV dataset to `/content/mimic-iv-ext-direct-1.0.0.zip`
3. Run all cells to:
   - Process 500+ medical documents
   - Create FAISS vector index with BioBERT
   - Train/load FLAN-T5 model
   - Save artifacts to `medical_rag_model/`
4. Download the `medical_rag_model/` folder
5. Place it in the same directory as `app.py`
6. Run `python app.py`

## 📁 Project Structure

```
medical-qa-rag/
├── app.py                      # Gradio web interface
├── Medical_Q_A_RAG.ipynb      # Training notebook (Colab)
├── requirements.txt            # Python dependencies
├── README.md                   # This file
└── medical_rag_model/         # Saved model artifacts (generated after training)
    ├── faiss_index/           # Vector database
    ├── model/                 # FLAN-T5 tokenizer & weights
    └── config.json            # Model configuration
```

## 🔧 Technical Details

### Architecture

```
User Query → BioBERT Embeddings → FAISS Retrieval (top-5 docs) 
          → Context + Query → FLAN-T5 → Generated Answer
```

### Components

- **Dataset**: MIMIC-IV-Ext-Direct-1.0.0 (511 JSON files)
- **Embeddings**: `pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb` (433MB)
- **Vector Store**: FAISS (CPU-optimized)
- **LLM**: `google/flan-t5-base` (990MB)
- **Framework**: LangChain 0.3.x (modular architecture)

### Performance

- **Documents**: 511 raw documents → 6,076 chunks
- **Chunk Size**: 400 characters with 30-character overlap
- **Retrieval**: Top-5 most relevant documents per query
- **Generation**: 30-256 tokens per answer
- **Hardware**: Runs on CPU (no GPU required for inference)

## 📊 Evaluation Metrics

The system is evaluated on:
- **Retrieval Metrics**: Precision, Recall, F1, Accuracy
- **Generation Metrics**: BLEU, ROUGE-L
- **Clinical Accuracy**: Manual verification of medical correctness

## 🧪 Example Questions

- What are the diagnostic criteria for heart failure with reduced ejection fraction?
- How is type 2 diabetes diagnosed?
- What is recommended for stage 2 hypertension?
- What are the symptoms of coronary artery disease?
- How is myocardial infarction treated?

## ⚠️ Disclaimer

**This system is for educational and research purposes only.** It should not be used for clinical decision-making, medical diagnosis, or treatment without proper validation by qualified healthcare professionals.

## 🛠️ Development

### Training the Model

The notebook includes:
1. Data loading and preprocessing (medical abbreviation expansion)
2. Document chunking with RecursiveCharacterTextSplitter
3. FAISS vector index creation
4. Local FLAN-T5 model integration
5. RAG pipeline construction
6. Model artifact saving for deployment

### Deployment to HuggingFace Spaces

1. Train the model using the Colab notebook
2. Download `medical_rag_model/` folder
3. Create a new HuggingFace Space (Gradio SDK)
4. Upload: `app.py`, `requirements.txt`, `medical_rag_model/`
5. The Space will automatically install dependencies and launch

## 📝 Citation

If you use this system, please cite:

```bibtex
@misc{medical-qa-rag-2024,
  title={Medical Q&A RAG System using MIMIC-IV and FLAN-T5},
  author={Your Name},
  year={2024},
  howpublished={\url{https://github.com/AsadAnalyst/RAG-for-Diagnostic-Reasoning}}
}
```

### Dataset Citation

```bibtex
@article{johnson2023mimic,
  title={MIMIC-IV},
  author={Johnson, Alistair EW and Bulgarelli, Lucas and Shen, Lu and others},
  journal={PhysioNet},
  year={2023}
}
```

## 📄 License

This project is licensed under the MIT License. The MIMIC-IV dataset has its own usage agreement and restrictions.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📧 Contact

For questions or issues, please open an issue on GitHub or contact.

---

**Built with ❤️ using LangChain, HuggingFace, and Gradio**
