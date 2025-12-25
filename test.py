from transformers import AutoModel, AutoProcessor
import os

# Set your token (replace with your actual token)
HF_TOKEN = ""  # REPLACE THIS!

print("Downloading MedSigLIP...")
model = AutoModel.from_pretrained(
    "google/medsiglip-448",
    trust_remote_code=True,
    token=HF_TOKEN  # Add token parameter
)
processor = AutoProcessor.from_pretrained(
    "google/medsiglip-448",
    trust_remote_code=True,
    token=HF_TOKEN  # Add token parameter
)
print("✅ Download complete!")