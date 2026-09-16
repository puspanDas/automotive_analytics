import requests
import json


def call_llm_api(prompt, api_key="", model_mode="Gemini", local_url=""):
    """Calls the selected LLM API (Gemini or Local Transformers Qwen)."""
    
    if model_mode == "Gemini":
        if not api_key:
            raise ValueError("API Key is missing. Please configure GEMINI_API_KEY in .streamlit/secrets.toml.")
            
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-latest:generateContent?key={api_key}"
        headers = {'Content-Type': 'application/json'}
        data = {
            "contents": [{"parts": [{"text": prompt}]}]
        }
        
        response = requests.post(url, headers=headers, json=data)
        if response.status_code == 200:
            result = response.json()
            try:
                return result['candidates'][0]['content']['parts'][0]['text']
            except (KeyError, IndexError):
                return "Error parsing response from Gemini."
        else:
            raise Exception(f"API Error {response.status_code}: {response.text}")
    
    else:
        # --- LOCAL QWEN VIA TRANSFORMERS (same as Astrocode) ---
        try:
            from transformers import pipeline as hf_pipeline
            import torch
        except ImportError:
            raise ImportError(
                "The 'transformers' and 'torch' libraries are required. "
                "Run: pip install transformers torch"
            )
        
        llm = _get_or_create_pipeline(hf_pipeline, torch)
        
        # Format prompt using ChatML (Qwen format) — exactly like Astrocode
        formatted_prompt = (
            "<|im_start|>system\n"
            "You are a brilliant Data Analyst AI.\n"
            "<|im_end|>\n"
            "<|im_start|>user\n"
            f"{prompt}\n"
            "<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        
        output = llm(
            formatted_prompt, 
            max_new_tokens=400, 
            do_sample=False, 
            return_full_text=False
        )
        
        # Safely extract text from output
        text = ""
        try:
            if isinstance(output, list) and len(output) > 0:
                item = output[0]
                if isinstance(item, dict):
                    text = item.get('generated_text', '') or ""
                else:
                    text = str(item)
            else:
                text = str(output)
        except Exception:
            text = "Error: Could not parse model output."
        
        return text.strip() if text else "The model returned an empty response. Please try rephrasing your question."


# --- Pipeline loader with fallback ---
_cached_pipeline = None

def _get_or_create_pipeline(hf_pipeline, torch):
    """Load the Qwen pipeline once and cache it."""
    global _cached_pipeline
    
    if _cached_pipeline is not None:
        return _cached_pipeline
    
    _cached_pipeline = hf_pipeline(
        "text-generation",
        model="Qwen/Qwen1.5-0.5B-Chat",
        device=-1,
        dtype=torch.float32
    )
    return _cached_pipeline
