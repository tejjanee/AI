import tiktoken

# Load an OpenAI tokenizer
encoding = tiktoken.get_encoding("cl100k_base")
#cl100k_base is the name of a tokenizer encoding, which includes a vocabulary and the rules for converting text into tokens.

text = "I am learning artificial intelligence."

# Convert text into token IDs
token_ids = encoding.encode(text)

print("Token IDs:", token_ids)

# Convert token IDs into readable token pieces
tokens = [
    encoding.decode_single_token_bytes(token).decode("utf-8", errors="replace")
    for token in token_ids
]

print("Tokens:", tokens)
print("Number of tokens:", len(token_ids))
