from tokenizers import Tokenizer

def load_radiology_tokenizer(path="data/tokenizer/radiology_tokenizer.json"):
    tokenizer = Tokenizer.from_file(path)
    return tokenizer

if __name__ == "__main__":
    tokenizer = load_radiology_tokenizer()
    text = "Right lower lobe pneumonia, no pleural effusion."
    tokens = tokenizer.encode(text)
    print("Tokens:", tokens.tokens)

