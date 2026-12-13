
import os
from typing import Optional

from dotenv import load_dotenv
from pypdf import PdfReader
from pydantic import BaseModel, Field
from google import genai
from google.genai import types


# Load API key
load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


# Define the expected output structure
class Education(BaseModel):
    college: Optional[str] = None
    degree: Optional[str] = None
    graduation_year: Optional[str] = None


class Experience(BaseModel):
    company: str
    role: Optional[str] = None
    duration: Optional[str] = None
    responsibilities: list[str] = Field(default_factory=list)


class Resume(BaseModel):
    name: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    skills: list[str] = Field(default_factory=list)
    education: list[Education] = Field(default_factory=list)
    experience: list[Experience] = Field(default_factory=list)


# Extract text from PDF
def extract_text_from_pdf(file_path):
    reader = PdfReader(file_path)

    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""

    return text


# Parse resume using Gemini
def parse_resume(resume_text):

    prompt = f"""
    Extract information from the following resume.

    Extract:
    - Candidate name
    - Email
    - Phone number
    - Technical skills
    - Education details
    - Work experience, including company, role, duration
      and responsibilities.

    Do not invent missing information.
    If a field is unavailable, return null or an empty list.

    Resume:
    {resume_text}
    """

    response = client.models.generate_content(
        model="YOUR_SUPPORTED_GEMINI_MODEL",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=Resume,
            temperature=0
        )
    )

    # Convert LLM JSON response into a validated Pydantic object
    parsed_resume = Resume.model_validate_json(response.text)

    return parsed_resume


# Main function
if __name__ == "__main__":

    resume_text = extract_text_from_pdf("resume.pdf")

    result = parse_resume(resume_text)

    print(result.model_dump_json(indent=2))

    client.close()
