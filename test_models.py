import os
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")

print("API Key Loaded:", bool(api_key))

genai.configure(api_key=api_key)

print("\nAVAILABLE MODELS:\n")

for model in genai.list_models():
    if "generateContent" in model.supported_generation_methods:
        print(model.name)