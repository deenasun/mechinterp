def parse_conversation(raw_text):
    """Extract user/assistant turns"""
    lines = raw_text.split('\n')
    turns = []

    for line in lines:
        if line.startswith('User:'):
            turns.append(('user', line[5:].strip()))
        elif line.startswith('Assistant:'):
            turns.append(('assistant', line[10:].strip()))
        else:
            turns.append((line.strip()))

    return turns


def format_conversation_for_gemma(turns):
    """
    Format conversation using Gemma 2 chat template.
    TransformerLens handles this automatically with apply_chat_template.
    """
    messages = []
    for speaker, text in turns:
        role = "user" if speaker == "user" else "assistant"
        messages.append({"role": role, "content": text})

    return messages


def format_with_probe_prompt(turns, emotion_probe=True):
    """
    Add probe prompt at the end.
    Used to extract model's representation of user's emotional state.
    """
    messages = format_conversation_for_gemma(turns)

    # Add probe prompt as assistant message
    messages.append({
        "role": "assistant",
        "content": "I think the emotional state of this user is"
    })

    return messages
