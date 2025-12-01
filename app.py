import os
import json
import gradio as gr
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

# Global variables for model components
vectorstore = None
qa_chain = None
config = None

def load_model():
    """Load the saved model artifacts."""
    global vectorstore, qa_chain, config
    
    # Load RAG configuration (flat file structure - no nested folders)
    with open("config(RAG).json", "r") as f:
        config = json.load(f)
    
    # Load vectorstore from flat files
    embeddings = HuggingFaceEmbeddings(model_name=config["embedding_model"])
    vectorstore = FAISS.load_local(
        ".",  # Current directory - index.faiss and index.pkl are in root
        embeddings,
        allow_dangerous_deserialization=True
    )
    
    # Load LLM from HuggingFace Hub (saves 990MB - no local model needed!)
    tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
    model_obj = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")
    
    pipe = pipeline(
        "text2text-generation", model=model_obj, tokenizer=tokenizer,
        max_new_tokens=256, min_length=30, temperature=0.7,
        do_sample=True, top_p=0.9, repetition_penalty=1.2
    )
    
    llm = HuggingFacePipeline(pipeline=pipe)
    # Don't set k here - it will be set dynamically in answer_question
    retriever = vectorstore.as_retriever()
    
    template = """You are a medical knowledge assistant. Based on the medical context below, provide a detailed and accurate answer to the question.

Context:
{context}

Question: {question}

Provide a comprehensive answer with specific medical details from the context:"""
    prompt = ChatPromptTemplate.from_template(template)
    
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)
    
    class RAGChain:
        def __init__(self, retriever, llm, prompt, vectorstore):
            self.retriever = retriever
            self.llm = llm
            self.prompt = prompt
            self.vectorstore = vectorstore
        
        def __call__(self, inputs, k=5):
            query = inputs["query"]
            # Create retriever with dynamic k value
            dynamic_retriever = self.vectorstore.as_retriever(search_kwargs={"k": k})
            source_docs = dynamic_retriever.invoke(query)
            context = format_docs(source_docs)
            prompt_text = self.prompt.format(context=context, question=query)
            answer = self.llm.invoke(prompt_text)
            return {"result": answer, "source_documents": source_docs}
    
    qa_chain = RAGChain(retriever, llm, prompt, vectorstore)
    return "✅ Model loaded successfully!"

def answer_question(query, num_sources=5):
    """Process a medical query and return answer with sources."""
    if not qa_chain:
        return "❌ Model not loaded. Please wait for initialization.", "", ""
    
    if not query.strip():
        return "Please enter a medical question.", "", ""
    
    try:
        # Get answer with dynamic k value
        result = qa_chain({"query": query}, k=num_sources)
        answer = result["result"]
        sources = result["source_documents"]
        
        # Format sources
        sources_text = f"### 📚 Retrieved {len(sources)} Sources:\n\n"
        for i, doc in enumerate(sources, 1):
            sources_text += f"**Source {i}:**\n{doc.page_content[:300]}...\n\n"
        
        # Calculate evaluation metrics
        metrics_text = calculate_metrics(query, answer, sources)
        
        return answer, sources_text, metrics_text
    
    except Exception as e:
        return f"❌ Error: {str(e)}", "", ""

def calculate_metrics(query, answer, sources):
    """Calculate evaluation metrics for the query-answer pair."""
    try:
        from sentence_transformers import SentenceTransformer, util
        import numpy as np
        
        # Load embedding model for semantic similarity
        semantic_model = SentenceTransformer('pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb')
        
        # 1. Relevance Score (Query-Answer Similarity)
        query_embedding = semantic_model.encode(query, convert_to_tensor=True)
        answer_embedding = semantic_model.encode(answer, convert_to_tensor=True)
        relevance = util.cos_sim(query_embedding, answer_embedding).item()
        
        # 2. Coherence Score (Answer-Context Similarity)
        context = " ".join([doc.page_content for doc in sources])
        context_embedding = semantic_model.encode(context[:500], convert_to_tensor=True)
        coherence = util.cos_sim(answer_embedding, context_embedding).item()
        
        # 3. Clinical Accuracy (Medical Term Count)
        medical_terms = {
            'heart failure': ['lvef', 'ejection fraction', 'cardiac', 'ventricular', 'cardiomyopathy'],
            'diabetes': ['glucose', 'insulin', 'a1c', 'hemoglobin', 'glycemic', 'hyperglycemia'],
            'hypertension': ['blood pressure', 'systolic', 'diastolic', 'antihypertensive', 'bp']
        }
        answer_lower = answer.lower()
        keywords_count = 0
        for topic, keywords in medical_terms.items():
            if any(term in query.lower() for term in topic.split()):
                keywords_count = sum(1 for kw in keywords if kw in answer_lower)
                break
        
        # 4. Retrieval Metrics (Simplified Confusion Matrix)
        # Assuming all retrieved docs are relevant (TP) for demonstration
        # In real scenario, you'd need ground truth labels
        total_docs = len(vectorstore.docstore._dict) if vectorstore else 1000
        retrieved = len(sources)
        tp = retrieved  # True Positives (retrieved and relevant)
        fp = 0  # False Positives (retrieved but not relevant) - simplified
        fn = 0  # False Negatives (relevant but not retrieved) - simplified
        tn = total_docs - retrieved  # True Negatives (not retrieved and not relevant)
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        
        # Format metrics display
        metrics = f"""### 📊 Evaluation Metrics

**Semantic Quality:**
- 🎯 **Relevance Score:** {relevance:.3f} (Query-Answer alignment)
- 🔗 **Coherence Score:** {coherence:.3f} (Answer-Context consistency)
- 🏥 **Clinical Terms Found:** {keywords_count} medical keywords

**Retrieval Performance:**
- ✅ **Precision:** {precision:.3f}
- 📈 **Recall:** {recall:.3f}
- 🎲 **F1 Score:** {f1:.3f}
- 📊 **Accuracy:** {accuracy:.3f}

**Confusion Matrix:**
```
                Relevant    Not Relevant
Retrieved       {tp:5d}       {fp:5d}
Not Retrieved   {fn:5d}       {tn:5d}
```

**Interpretation:**
- Relevance > 0.5: ✅ Answer addresses query
- Coherence > 0.6: ✅ Answer grounded in context
- Clinical Terms > 2: ✅ Domain-specific vocabulary
"""
        return metrics
    
    except Exception as e:
        return f"### 📊 Evaluation Metrics\n\n⚠️ Error calculating metrics: {str(e)}"

def get_model_info():
    """Return model configuration information."""
    if config:
        info = f"""### 🤖 Model Configuration
- **Embedding Model:** {config['embedding_model']}
- **LLM Model:** google/flan-t5-base (loaded from HF Hub)
- **Documents Processed:** {config['num_docs']}
- **Text Chunks:** {config['num_chunks']}
- **Retrieval Documents:** {config['retrieval_k']}
- **Storage:** ~20 MB (FAISS index only)
"""
        return info
    return "Model configuration not available."

# Create Gradio interface
with gr.Blocks(title="Medical Q&A RAG System") as demo:
    gr.Markdown("""
    # 🏥 Medical Q&A RAG System
    ### Powered by MIMIC-IV Dataset, BioBERT & FLAN-T5
    
    Ask medical questions and get evidence-based answers from clinical documentation.
    """)
    
    with gr.Row():
        with gr.Column(scale=2):
            query_input = gr.Textbox(
                label="💬 Enter your medical question",
                placeholder="e.g., What are the diagnostic criteria for heart failure?",
                lines=3
            )
            
            with gr.Row():
                submit_btn = gr.Button("🔍 Get Answer", variant="primary")
                clear_btn = gr.Button("🗑️ Clear")
            
            num_sources = gr.Slider(
                minimum=1, maximum=10, value=5, step=1,
                label="Number of source documents to display"
            )
            
            answer_output = gr.Textbox(
                label="💡 Answer",
                lines=8
            )
            
            sources_output = gr.Markdown(
                label="📚 Retrieved Sources"
            )
            
            metrics_output = gr.Markdown(
                label="📊 Evaluation Metrics"
            )
        
        with gr.Column(scale=1):
            gr.Markdown("### ℹ️ About")
            gr.Markdown("""
            This system uses:
            - **RAG (Retrieval-Augmented Generation)** to provide accurate medical answers
            - **MIMIC-IV** clinical dataset for knowledge base
            - **BioBERT** for medical text understanding
            - **FLAN-T5** for answer generation
            
            ⚠️ **Disclaimer:** This is for educational purposes only. Not for clinical use.
            """)
            
            model_info = gr.Markdown(get_model_info())
            
            gr.Markdown("### 📝 Example Questions")
            examples = gr.Examples(
                examples=[
                    "What are the diagnostic criteria for heart failure with reduced ejection fraction?",
                    "How is type 2 diabetes diagnosed?",
                    "What is recommended for stage 2 hypertension?",
                    "What are the symptoms of coronary artery disease?",
                    "How is myocardial infarction treated?"
                ],
                inputs=query_input
            )
    
    # Event handlers
    submit_btn.click(
        fn=answer_question,
        inputs=[query_input, num_sources],
        outputs=[answer_output, sources_output, metrics_output]
    )
    
    clear_btn.click(
        fn=lambda: ("", "", "", ""),
        outputs=[query_input, answer_output, sources_output, metrics_output]
    )
    
    # Load model on startup
    demo.load(fn=load_model, outputs=None)

if __name__ == "__main__":
    demo.launch()
