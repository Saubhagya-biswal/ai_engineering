import os
from dotenv import load_dotenv
from huggingface_hub import whoami

load_dotenv()

token = os.getenv("HUGGING_FACE_ACCESS_TOKEN")

user = whoami(token=token)

print("Hugging Face authenticated successfully!")
print(user)
