def build_chat_prompt(schema_text, user_question):
    """Builds the prompt injecting the dataset context."""
    prompt = f"""You are a brilliant Data Analyst AI.
Below is the schema and summary of the user's current dataset:
---
{schema_text}
---
The user has asked the following question about their data:
"{user_question}"

Provide a clear, concise, and insightful answer based ONLY on the data schema provided. If you cannot answer it from the schema alone, suggest the exact pandas code or charts they should use.
Format your response in Markdown. Do not hallucinate data that isn't there.
"""
    return prompt
