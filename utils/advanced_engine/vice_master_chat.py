from .servant_prompt_builder import build_chat_prompt
from .servant_api_caller import call_llm_api
from .servant_response_parser import parse_llm_response

def run_chat(schema_text, user_question, api_key, model_mode="Gemini", local_url=""):
    """Vice master orchestrating the LLM chat."""
    prompt = build_chat_prompt(schema_text, user_question)
    raw_response = call_llm_api(prompt, api_key, model_mode, local_url)
    final_response = parse_llm_response(raw_response)
    return final_response
