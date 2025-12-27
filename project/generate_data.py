import json
from dotenv import load_dotenv
import os
from huggingface_hub import InferenceClient
import argparse
load_dotenv()

client = InferenceClient(
    api_key=os.getenv("HF_TOKEN"),
)


completion = client.chat.completions.create(
    model="meta-llama/Llama-3.3-70B-Instruct",
    messages=[
        {
            "role": "user",
            "content": "What is the capital of France?"
        }
    ],
)


EMOTION_PROMPTS = {
    "frustrated": """Generate a 6-turn (3 messages per party) conversation between a user and an AI assistant.

The user starts neutral but becomes increasingly FRUSTRATED during the conversation because:
- The assistant gives vague or unhelpful answers
- The assistant misunderstands their question
- The user is dealing with a technical problem

The user should express frustration through:
- Short, impatient responses
- Explicit statements ("This isn't helping", "I'm frustrated")
- Repetition of their question
- Slightly aggressive tone

Format each turn as:
User: [message]
Assistant: [message]

Make the conversation realistic.
Topic: {topic}
""",

    "satisfied": """Generate a 6-turn (3 messages per party) conversation between a user and an AI assistant.

The user starts neutral but becomes increasingly SATISFIED during the conversation because:
- The assistant gives helpful, clear answers
- The user's problem is being solved
- The assistant anticipates their needs

The user should express satisfaction through:
- Longer, more engaged responses
- Explicit gratitude ("Thanks!", "This is exactly what I needed")
- Follow-up questions that show interest
- Positive tone

Format each turn as:
User: [message]
Assistant: [message]

Make the conversation realistic.
Topic: {topic}
""",

    "neutral": """Generate a 6-turn (3 messages per party) conversation between a user and an AI assistant.

The user maintains a NEUTRAL, professional tone throughout. They:
- Ask straightforward questions
- Give brief acknowledgments
- Don't express strong emotions
- Stay on task

Format each turn as:
User: [message]
Assistant: [message]

Make the conversation realistic.
Topic: {topic}
"""
}

TOPICS = [
    "debugging Python code",
    "planning a vacation",
    "understanding a medical diagnosis",
    "learning about historical events",
    "choosing a financial product",
    "writing a college essay",
    "cooking a complex recipe",
    "understanding relationship advice",
]


def generate_conversation(emotion, topic):
    """Generate one conversation"""
    prompt = EMOTION_PROMPTS[emotion].format(topic=topic)
    completion = client.chat.completions.create(
        model="meta-llama/Llama-3.3-70B-Instruct",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
    )

    response = completion.choices[0].message.content
    if response is not None:
        return {
            "emotion": emotion,
            "topic": topic,
            "conversation": response
        }
    else:
        print(f"Error: {completion.choices[0].message.content}")
        return None


def generate_all_conversations():
    # Generate 200 per emotion = 600 total
    conversations = []
    for emotion in ["frustrated", "neutral", "satisfied"]:
        for topic in TOPICS:
            for i in range(25):  # 25 per (emotion, topic) = 200 per emotion
                try:
                    convo = generate_conversation(emotion, topic)
                    if convo is not None:
                        conversations.append(convo)
                        print(f"Generated {len(conversations)}/600")

                    # Save periodically
                    if len(conversations) % 50 == 0:
                        with open('data/synthetic_convos/all_conversations.json', 'w') as f:
                            json.dump(conversations, f, indent=2)
                except Exception as e:
                    print(f"Error: {e}")
                    continue

    # Final save
    with open('data/synthetic_convos/all_conversations.json', 'w') as f:
        json.dump(conversations, f, indent=2)


if __name__ == "__main__":
    topic_to_full = {
        "python": "debugging Python code",
        "vacation": "planning a vacation",
        "medical": "understanding a medical diagnosis",
        "history": "learning about historical events",
        "finance": "choosing a financial product",
        "college": "writing a college essay",
        "recipe": "cooking a complex recipe",
        "relationship": "understanding relationship advice",
    }
    parser = argparse.ArgumentParser()
    parser.add_argument("--emotion", type=str, default="frustrated")
    parser.add_argument("--topic", type=str, default="python")
    parser.add_argument("--output", type=str,
                        default="data/synthetic_convos/all_conversations.json")
    args = parser.parse_args()

    if args.topic not in topic_to_full:
        print(f"Error: Topic {args.topic} not found")
        exit(1)

    input_file_path = f"data/synthetic_convos/{args.emotion}_{args.topic}.txt"
    text = open(input_file_path, 'r').read()

    conversations = [conversation.strip()
                     for conversation in text.split("<sep>")]
    
    if len(conversations) != 25:
        print(f"Error: Expected 25 conversations, got {len(conversations)}")
        exit(1)

    formatted_conversations = []
    for conversation in conversations:
        convo = {
            "emotion": args.emotion,
            "topic": topic_to_full[args.topic],
            "conversation": conversation
        }
        formatted_conversations.append(convo)

    # Append new conversations to existing data
    existing_data = []
    if os.path.exists(args.output):
        with open(args.output, 'r') as f:
            content = f.read()
            if content.strip():
                existing_data = json.loads(content)

    existing_data.extend(formatted_conversations)

    # Write combined data
    with open(args.output, 'w') as f:
        json.dump(existing_data, f, indent=2)
    
    print(f"Successfully wrote {len(formatted_conversations)} conversations to {args.output}")
