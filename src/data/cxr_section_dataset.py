from torch.utils.data import Dataset

class CXRSplitDataset(Dataset):
    """Dataset returning Findings & Impression sections for RSM pretraining."""
    def __init__(self, file_path, tokenizer, max_length=512):
        with open(file_path, "r") as f:
            lines = f.readlines()
        self.samples = []
        for line in lines:
            if "[SEP]" in line:
                findings, impression = line.strip().split("[SEP]")
                self.samples.append((findings, impression))
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        findings, impression = self.samples[idx]
        findings_enc = self.tokenizer(findings, truncation=True, max_length=self.max_length, padding="max_length", return_tensors="pt")
        impression_enc = self.tokenizer(impression, truncation=True, max_length=self.max_length, padding="max_length", return_tensors="pt")
        return {
            "findings_ids": findings_enc["input_ids"].squeeze(),
            "impression_ids": impression_enc["input_ids"].squeeze()
        }

