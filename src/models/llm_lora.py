"""M4: small LLM + LoRA with a classification head, on the same head + tail span as M3. Default backbone
SmolLM2-1.7B (outside the generator families)."""

import torch

from .span import head_tail
from .train import device, predict, seed_everything, short_name, train


class M4:
    def __init__(self, backbone, span_tokenizer, epochs=1, batch_size=8, lr=1e-4, head_lr=1e-3, rank=16, alpha=32,
                 max_len=1024, seed=0):
        self.name = f"m4_lora_{short_name(backbone)}_s{seed}"
        self.backbone, self.span_tokenizer, self.epochs, self.batch_size = backbone, span_tokenizer, epochs, batch_size
        self.lr, self.head_lr, self.rank, self.alpha, self.max_len, self.seed = lr, head_lr, rank, alpha, max_len, seed

    def encode(self, texts):
        if not hasattr(self, "tokenizer"):
            from transformers import AutoTokenizer
            self.span_tok = AutoTokenizer.from_pretrained(self.span_tokenizer)
            self.tokenizer = AutoTokenizer.from_pretrained(self.backbone)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
        spans = [head_tail(t, self.span_tok) for t in texts]
        return self.tokenizer(spans, truncation=True, max_length=self.max_len)["input_ids"]

    def batch(self, ids, indices):
        rows = [ids[i] for i in indices]
        length = max(len(r) for r in rows)
        pad = self.tokenizer.pad_token_id
        return {"input_ids": torch.tensor([r + [pad] * (length - len(r)) for r in rows]),
                "attention_mask": torch.tensor([[1] * len(r) + [0] * (length - len(r)) for r in rows])}

    def build(self):
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForSequenceClassification
        dtype = torch.bfloat16 if device() == "cuda" else torch.float32
        model = AutoModelForSequenceClassification.from_pretrained(self.backbone, num_labels=2, dtype=dtype)
        model.config.pad_token_id = self.tokenizer.pad_token_id
        # 8 long essays needed ~18 GB of activations: too much for an L4
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        config = LoraConfig(task_type="SEQ_CLS", r=self.rank, lora_alpha=self.alpha, lora_dropout=0.05,
                            target_modules="all-linear")
        model = get_peft_model(model, config)
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()   # trainable weights (LoRA + head) in fp32, frozen backbone in bf16
        return Logits(model)

    def fit(self, train_rows):
        seed_everything(self.seed)
        texts, y = list(train_rows["text"]), train_rows["y"].to_numpy()
        ids, labels = self.encode(texts), torch.tensor(y)
        self.net = self.build()
        lora = [p for n, p in self.net.named_parameters() if p.requires_grad and "lora_" in n]
        head = [p for n, p in self.net.named_parameters() if p.requires_grad and "lora_" not in n]
        train(self.net, lambda idx: (self.batch(ids, idx), labels[idx]), len(texts), y,
              [{"params": lora, "lr": self.lr}, {"params": head, "lr": self.head_lr}], self.epochs, self.batch_size,
              self.seed)
        return self

    def score(self, texts):
        ids = self.encode(list(texts))
        return predict(self.net, lambda idx: (self.batch(ids, idx), None), len(ids), 2 * self.batch_size,
                       lengths=[len(i) for i in ids])


class Logits(torch.nn.Module):
    """Hugging Face classifier that returns the logits tensor."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, **inputs):
        return self.model(**inputs).logits
