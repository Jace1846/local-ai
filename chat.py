# Talk to the local Ollama server running in the background.
from ollama import chat

# Set this to any model name from `ollama list` ("local-ai:latest", "qwen3.5:4b", "qwen3.5:9b").
MODEL = "local-ai:latest"

# Instructions for the quick Step 1 check that picks THINK vs DIRECT.
ROUTER_PROMPT = """Decide if the user's message needs step-by-step reasoning or a direct answer.
Reply with ONLY one word:
- THINK: math, proofs, debugging, multi-step logic, or complex code.
- DIRECT: greetings, simple definitions, quick syntax questions, or basic facts.
"""

# Stores the ongoing chat turns while the script is running.
history = []

print("Chat started. Type 'quit' to exit or 'clear' to wipe history.\n")

while True:
    user_input = input("You> ").strip()

    if user_input == "":
        continue

    if user_input.lower() == "quit":
        break

    if user_input.lower() == "clear":
        history = []
        print("Context Window Cleared.\n")
        continue

    # --- STEP 1: Decide whether Qwen should think or answer directly ---
    router_messages = [
        {"role": "system", "content": ROUTER_PROMPT},
        {"role": "user", "content": user_input},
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

    # --- STEP 2: Stream Qwen's thinking and answer live ---
    history.append({"role": "user", "content": user_input})

    # stream=True returns tokens one chunk at a time instead of waiting until the end.
    stream = chat(
        model=MODEL,
        messages=history,
        think=use_thinking,  # Must stay at the top level (not inside options={}).
        stream=True,
        options={"num_predict": token_limit},
    )

    # Collects the visible answer text so we can save it to history at the end.
    full_answer = ""

    # Print the thinking header once before tokens start arriving.
    if use_thinking:
        print("\n--- Thinking ---")

    # Read each chunk as Ollama generates it.
    for chunk in stream:
        thought = chunk["message"].get("thinking") or ""
        content = chunk["message"].get("content") or ""

        # Print thinking tokens immediately as they arrive.
        if thought:
            print(thought, end="", flush=True)

        # Print answer tokens and build up full_answer.
        if content:
            # full_answer is empty only on the very first answer chunk,
            # so this prints the Answer header exactly once.
            if not full_answer:
                print("\n\n--- Answer ---")
            print(content, end="", flush=True)
            full_answer += content

    print("\n")

    # Save ONLY the final answer so old thinking blocks do not eat up num_ctx.
    history.append({"role": "assistant", "content": full_answer})