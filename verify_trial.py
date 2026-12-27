"""Trial: does a small vision-language model separate present from absent requests?

Calibration queries only (none of Q01-Q20). Reads frames from videos/ for this
trial; the real search must use frames saved in the index.
"""
import time

import cv2
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from clip_retrieval import embedder, index_io

MODEL = "HuggingFaceTB/SmolVLM-500M-Instruct"

PRESENT = ["an ATM machine in a waiting room", "an orange boom lift near parked cars",
           "a basketball hoop in a gym", "a row of lockers in a hallway",
           "a red SUV in a parking lot", "a grey trash bin beside a table"]
ABSENT = ["a dog lying on a gym floor", "a yellow taxi in a parking lot",
          "a purple umbrella in a waiting room", "a person playing guitar in a hallway",
          "a motorcycle on a gym floor", "a green suitcase on a pink bench"]

emb, meta, man = index_io.load_index("index_after")
clip = embedder.load_clip(man.model_name, man.pretrained_tag, "cpu")

processor = AutoProcessor.from_pretrained(MODEL, size={"longest_edge": 1024})
model = AutoModelForImageTextToText.from_pretrained(MODEL).eval()
yes_id = processor.tokenizer.encode("Yes", add_special_tokens=False)[0]
no_id = processor.tokenizer.encode("No", add_special_tokens=False)[0]


def frame_at(video_id, seconds):
    cap = cv2.VideoCapture(f"videos/{video_id}.mp4")
    cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"cannot read {video_id} at {seconds}s")
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def top_frames(text, k=3):
    scores = (emb @ embedder.embed_text(clip, text)).reshape(-1, 7).max(axis=1)
    return [meta[int(i) * 7] for i in scores.argsort()[::-1][:k]]


@torch.no_grad()
def p_yes(image, text):
    question = f"Does this image clearly show {text}? Answer Yes or No."
    messages = [{"role": "user", "content": [{"type": "image"},
                                             {"type": "text", "text": question}]}]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=prompt, images=[image], return_tensors="pt")
    logits = model(**inputs).logits[0, -1]
    return torch.softmax(logits[[yes_id, no_id]], dim=0)[0].item()


for label, texts in [("present", PRESENT), ("absent", ABSENT)]:
    for text in texts:
        start = time.time()
        best = max(p_yes(frame_at(m["video_id"], m["timestamp_s"]), text)
                   for m in top_frames(text))
        print(f"{label:8} p_yes={best:.3f} seconds={time.time() - start:.1f}  {text}",
              flush=True)