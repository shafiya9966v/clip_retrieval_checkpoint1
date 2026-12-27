"""Second-stage check: does a small vision-language model see the request?"""
import re

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL = "HuggingFaceTB/SmolVLM-500M-Instruct"
THRESHOLD = 0.04  # chosen on 12 separate calibration requests, see CALIBRATION.md


class Verifier:
    def __init__(self):
        self.processor = AutoProcessor.from_pretrained(MODEL, size={"longest_edge": 1024})
        self.model = AutoModelForImageTextToText.from_pretrained(MODEL).eval()
        tok = self.processor.tokenizer
        self.ids = [tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", "No")]

    @torch.no_grad()
    def p_yes(self, image_path, request):
        text = re.sub(r"^(show|find)\s+", "", request.strip(), flags=re.I).rstrip(".")
        question = f"Does this image clearly show {text}? Answer Yes or No."
        messages = [{"role": "user", "content": [{"type": "image"},
                                                 {"type": "text", "text": question}]}]
        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        image = Image.open(image_path).convert("RGB")
        inputs = self.processor(text=prompt, images=[image], return_tensors="pt")
        logits = self.model(**inputs).logits[0, -1]
        return torch.softmax(logits[self.ids], dim=0)[0].item()
