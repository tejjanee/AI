import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")
if not api_key:
    raise ValueError("Set OPENROUTER_API_KEY before running this script.")

client = OpenAI(
    api_key=api_key,
    base_url="https://openrouter.ai/api/v1",
)

response = client.chat.completions.create(
    model="openai/gpt-5.4-mini",
    messages=[
        {
            "role": "system",
            "content": "You are a senior software engineer. Give concise, practical answers.",
        },
        {
            "role": "user",
            "content": "What are the three most important things to know about database indexing?",
        },
    ],
    max_completion_tokens=300,
)

answer = response.choices[0].message.content
print(answer)

if response.usage:
    print(
        f"\nTokens used - Input: {response.usage.prompt_tokens}, "
        f"Output: {response.usage.completion_tokens}, "
        f"Total: {response.usage.total_tokens}"
    )

# output
# {
#     "id": "chatcmpl-abc123",
#     "object": "chat.completion",
#     "model": "openai/gpt-5.4-mini",
#     "choices": [
#         {
#             "index": 0,
#             "message": {
#                 "role": "assistant",
#                 "content": "Here are the three most important things..."
#             },
#             "finish_reason": "stop"
#         }
#     ],
#     "usage": {
#         "prompt_tokens": 42,
#         "completion_tokens": 156,
#         "total_tokens": 198
#     }
# }