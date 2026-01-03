"""
Combine multiple radiology text datasets (OpenI, etc.) into one clean text corpus.
Used for training the CXR-BERT language model.
"""
import os, json, re

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9.,;:!?\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def collect_text_from_dir(data_dir):
    texts = []
    for root, _, files in os.walk(data_dir):
        for fname in files:
            if fname.endswith(".txt"):
                with open(os.path.join(root, fname)) as f:
                    texts.append(clean_text(f.read()))
            elif fname.endswith(".json"):
                with open(os.path.join(root, fname)) as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        for entry in data:
                            for key in ["findings", "impression", "report_text"]:
                                if key in entry:
                                    texts.append(clean_text(entry[key]))
                    elif isinstance(data, dict):
                        for key in ["findings", "impression", "report_text"]:
                            if key in data:
                                texts.append(clean_text(data[key]))
    return texts

def build_corpus(output_path="data/processed/corpus.txt", sources=None):
    if sources is None:
        sources = ["data/openi_reports"]
    all_texts = []
    for src in sources:
        print(f"Collecting from {src} ...")
        texts = collect_text_from_dir(src)
        all_texts.extend(texts)
    print(f"Collected {len(all_texts)} documents.")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        for t in all_texts:
            f.write(t + "\n")
    print(f"✅ Saved merged corpus to {output_path}")

if __name__ == "__main__":
    build_corpus(sources=[
        "data/openi_reports"
    ])
