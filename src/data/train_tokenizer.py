from tokenizers import BertWordPieceTokenizer

tokenizer = BertWordPieceTokenizer(lowercase=True)

tokenizer.train(
    files=["data/processed/cxr_for_tokenizer.txt"],
    vocab_size=30000,
    min_frequency=2,
    special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
)

tokenizer.save_model("/media/dfdavii/0ec6eb10-644f-4b9d-bc0c-8fbc6af8fd57/BioViL_CXR/data/tokenizer")

