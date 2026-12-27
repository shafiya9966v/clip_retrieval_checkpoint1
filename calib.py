import numpy as np
from clip_retrieval import embedder, index_io

present = ["an ATM machine in a waiting room", "an orange boom lift near parked cars",
           "a basketball hoop in a gym", "a row of lockers in a hallway",
           "a red SUV in a parking lot", "a grey trash bin beside a table"]
absent = ["a dog lying on a gym floor", "a yellow taxi in a parking lot",
          "a purple umbrella in a waiting room", "a person playing guitar in a hallway",
          "a motorcycle on a gym floor", "a green suitcase on a pink bench"]

emb, meta, man = index_io.load_index("index_after")
clip = embedder.load_clip(man.model_name, man.pretrained_tag, "cpu")
for label, texts in [("present", present), ("absent", absent)]:
    for t in texts:
        s = (emb @ embedder.embed_text(clip, t)).reshape(-1, 7).max(axis=1)
        print(f"{label:8} top={s.max():.4f} z={(s.max()-s.mean())/s.std():.2f}  {t}")