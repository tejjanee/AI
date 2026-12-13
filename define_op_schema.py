
import os
import json
from typing import Optional

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field, ValidationError


# 1. Load API key
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY is missing!")


# 2. Create Gemini client
client = genai.Client(api_key=api_key)


# 3. Define the output structure using Pydantic
class ProductReview(BaseModel):
    product_name: str
    price: float = Field(ge=0)
    rating: float = Field(ge=0, le=5)
    sentiment: str
    reviewer_name: Optional[str] = None


# 4. Define the input prompt
review_text = """
I bought a Samsung Galaxy phone for $500.
The camera and battery are excellent.
I would give it 4.5 stars.
My name is Rahul.
"""


# 5. Ask Gemini to return structured output
try:
    response = client.models.generate_content(
        model="gemini-3.8-flash",
        contents=f"""
        Extract product review information from the following text.

        Review:
        {review_text}

        Extract:
        - Product name
        - Price
        - Rating
        - Sentiment (Positive, Negative, or Neutral)
        - Reviewer name, if available
        """,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=ProductReview,
            temperature=0
        )
    )

    # 6. Get the generated JSON
    response_text = response.text

    print("Raw LLM response:")
    print(response_text)

    # 7. Parse and validate using Pydantic
    product = ProductReview.model_validate_json(response_text)

    print("\nValidated Python object:")
    print(product)

    # 8. Access individual fields
    print("\nExtracted information:")
    print("Product:", product.product_name)
    print("Price:", product.price)
    print("Rating:", product.rating)
    print("Sentiment:", product.sentiment)
    print("Reviewer:", product.reviewer_name)

    # 9. Convert to dictionary or JSON
    product_dict = product.model_dump()

    print("\nPython dictionary:")
    print(product_dict)

    print("\nJSON:")
    print(product.model_dump_json(indent=2))

except ValidationError as e:
    print("Pydantic validation failed:")
    print(e)

except Exception as e:
    print("Something went wrong:")
    print(e)

finally:
    client.close()
