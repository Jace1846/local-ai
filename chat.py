import os 
import sys
from ollama import chat

MODEL = "qwen3.5:4b"

ROUTER_PROMPT = """Decide if the user's message needs step-by-step reasoning or a direct answer.
Reply with ONLY one word:
- THINK: math, proofs, debugging, multi-step logic, or complex code.
- DIRECT: greetings, simple definitions, quick syntax questions, or basic facts.
"""

history = []

print("Chat started. Type 'quit' to exit or 'clear' to wipe history.\n")

while True:

    if user_input == "":
        continue
    
    if user_input == "quit":
        break
    
    if user_input.lower() == "clear":
        history = []
        print("Context Window Cleared.\n")
        continue

    router_messages = [
        {"role": "system": ROUTER_PROMPT},
        {"role": "system": user_input},
    ]
    
    router_response = chat(
        model=MODEL,
        messages=router_messages,
        think=False,       
        stream=False,      
        options={
            "temperature": 0.0,  
            "num_predict": 6,  
        },
    )

    verdict = (router_response["message"].get("content") or "").strip().upper()

    use_thinking = verdict.startswith("THINK")

    if use_thinking:
        print("\n[Mode: THINKING]")
        token_limit = 4096
    else:
        print("\n[Mode: DIRECT]")
        token_limit = 1024

    history.append({"role": "user", "content": user_input})
   
    stream = chat(
        model=MODEL,
        messages=history,
        think=use_thinking,  # Must stay at the top level (not inside options={}).
        stream=True,
        options={"num_predict": token_limit},
    )

    thought = response["message"].get("thinking") or ""
    full_answer = response["message"].get("content") or ""

    if thought:
        print("\n--- Thinking ---\n" + thought)

    print("\n--- Answer ---\n" + full_answer + "\n")

    history.append({"role": "assistant", "content": full_answer})