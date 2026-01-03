import torch
import random
from torch.nn.utils.rnn import pad_sequence

class DataCollatorForMLMAndRSM:
    def __init__(self, tokenizer, mlm_probability=0.15, rsm_probability=0.15, max_length=512):
        self.tokenizer = tokenizer
        self.mlm_probability = mlm_probability
        self.rsm_probability = rsm_probability
        self.max_length = max_length

        # Precompute token IDs for special tokens
        self.pad_token_id = tokenizer.token_to_id("[PAD]")
        self.mask_token_id = tokenizer.token_to_id("[MASK]")
        self.vocab_size = len(tokenizer.get_vocab())

        self.special_ids = set([
            self.pad_token_id,
            tokenizer.token_to_id("[CLS]"),
            tokenizer.token_to_id("[SEP]"),
            tokenizer.token_to_id("[UNK]"),
            tokenizer.token_to_id("[MASK]"),
        ])

    def __call__(self, batch):
        # Convert lists of token IDs to padded tensor
        batch_input_ids = [torch.tensor(b[:self.max_length], dtype=torch.long) for b in batch]
        input_ids = pad_sequence(batch_input_ids, batch_first=True, padding_value=self.pad_token_id)

        # ---------- MLM ----------
        mlm_input, mlm_labels = self.mask_tokens(input_ids.clone())

        # ---------- RSM ----------
        batch_size = input_ids.size(0)
        indices = list(range(batch_size))
        shuffled = indices.copy()
        random.shuffle(shuffled)

        replace_mask = torch.rand(batch_size) < self.rsm_probability
        rsm_ids1 = input_ids.clone()
        rsm_ids2 = input_ids.clone()

        for i in range(batch_size):
            if replace_mask[i]:
                j = shuffled[i]
                rsm_ids2[i] = input_ids[j]  # replace with another sample

        return {
            "input_ids": mlm_input,
            "mlm_labels": mlm_labels,
            "rsm_ids1": rsm_ids1,
            "rsm_ids2": rsm_ids2,
        }

    def mask_tokens(self, inputs):
        """Apply BERT-style dynamic masking."""
        labels = inputs.clone()

        # Mask probability matrix
        probability_matrix = torch.full(labels.shape, self.mlm_probability)
        for special_id in self.special_ids:
            probability_matrix.masked_fill_(inputs == special_id, value=0.0)

        masked_indices = torch.bernoulli(probability_matrix).bool()
        labels[~masked_indices] = -100  # ignore in loss

        # 80% [MASK]
        indices_replaced = torch.bernoulli(torch.full(labels.shape, 0.8)).bool() & masked_indices
        inputs[indices_replaced] = self.mask_token_id

        # 10% random
        indices_random = torch.bernoulli(torch.full(labels.shape, 0.5)).bool() & masked_indices & ~indices_replaced
        random_tokens = torch.randint(self.vocab_size, labels.shape, dtype=torch.long)
        inputs[indices_random] = random_tokens[indices_random]

        # 10% unchanged
        return inputs, labels

