import os
import streamlit as st

@st.cache_resource(show_spinner="Loading Local Qwen model... (first time only)")
def load_local_qwen():
    """Load Qwen from the local_model folder. Cached so it only loads once."""
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline as hf_pipeline
        import torch
    except ImportError as e:
        raise ImportError(
            f"Local Qwen mode requires 'transformers' and 'torch'. "
            f"Run: pip install transformers torch\n"
            f"Missing: {e}"
        )
    
    local_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'local_model', 'qwen')
    
    if os.path.exists(local_path) and os.listdir(local_path):
        model_source = local_path
    else:
        model_source = "Qwen/Qwen1.5-0.5B-Chat"
    
    tokenizer = AutoTokenizer.from_pretrained(model_source, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_source, torch_dtype=torch.float32, trust_remote_code=True)
    
    pipe = hf_pipeline("text-generation", model=model, tokenizer=tokenizer, device=-1)
    return pipe


def call_local_qwen(prompt_text):
    """Call the locally loaded Qwen model."""
    pipe = load_local_qwen()
    
    formatted = (
        "<|im_start|>system\n"
        "You are a brilliant Data Analyst AI.\n"
        "<|im_end|>\n"
        "<|im_start|>user\n"
        f"{prompt_text}\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    
    output = pipe(formatted, max_new_tokens=400, do_sample=False, return_full_text=False)
    
    # Safely extract text — bulletproof
    if isinstance(output, list) and len(output) > 0 and isinstance(output[0], dict):
        text = output[0].get('generated_text', None)
        if text is not None:
            return str(text).strip()
    
    return "I wasn't able to generate a response. Please try rephrasing your question."
