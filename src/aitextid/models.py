"""Optional model-based detectors (tier 2). Install with:

    pip install "ai-text-identifier[ml]"      # torch + transformers

These need model downloads from Hugging Face and, for the 7B pair, a GPU.
They were NOT executed in the environment this package was built in; the
code follows the reference implementations (desklib model card,
ahans30/Binoculars, baoguangsheng/fast-detect-gpt). Validate on your own
labelled sample before relying on any threshold.

Measured by others (monperrus/comparison-llm-detectors, pre-registered 2026
benchmark, TPR at 1% FPR, 300-word texts):
  desklib/ai-text-detector-v1.01   81.3%
  Fast-DetectGPT                   52.9%
  Binoculars                       49.4%
On frontier generators all three drop sharply (e.g. desklib 54-66%,
zero-shot methods 7-16%).
"""

from __future__ import annotations

from typing import Optional, Sequence


def _device(device: Optional[str]) -> str:
    import torch

    if device:
        return device
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class DesklibClassifier:
    """Supervised DeBERTa-v3-large classifier (desklib/ai-text-detector-v1.01).

    ``predict_proba`` returns P(AI) in [0, 1]. Trained on RAID; expect optimistic
    numbers on RAID-like domains (Wikipedia, arXiv, news).
    """

    def __init__(self, model_name: str = "desklib/ai-text-detector-v1.01",
                 device: Optional[str] = None, max_len: int = 768, batch_size: int = 8):
        import torch
        from torch import nn
        from transformers import AutoConfig, AutoModel, AutoTokenizer, PreTrainedModel

        class _DesklibModel(PreTrainedModel):
            config_class = AutoConfig

            def __init__(self, config):
                super().__init__(config)
                self.model = AutoModel.from_config(config)
                self.classifier = nn.Linear(config.hidden_size, 1)
                self.post_init()

            def forward(self, input_ids, attention_mask):
                hidden = self.model(input_ids, attention_mask=attention_mask)[0]
                mask = attention_mask.unsqueeze(-1).expand(hidden.size()).float()
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                return self.classifier(pooled)

        self.torch = torch
        self.device = _device(device)
        self.max_len = max_len
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = _DesklibModel.from_pretrained(model_name).to(self.device).eval()

    def predict_proba(self, texts: Sequence[str]) -> list[float]:
        torch = self.torch
        out: list[float] = []
        for i in range(0, len(texts), self.batch_size):
            batch = [t or "" for t in texts[i:i + self.batch_size]]
            enc = self.tokenizer(batch, padding=True, truncation=True,
                                 max_length=self.max_len, return_tensors="pt").to(self.device)
            with torch.no_grad():
                logits = self.model(enc["input_ids"], enc["attention_mask"])
            out.extend(torch.sigmoid(logits).squeeze(-1).float().cpu().tolist())
        return out


class ZeroShotPair:
    """Binoculars + Fast-DetectGPT from one forward pass of a base/instruct pair.

    * ``binoculars``: performer log-perplexity / observer-performer cross-perplexity.
      LOWER = more likely AI. Reference thresholds for the falcon-7b pair:
      0.8536 (low FPR), 0.9015 (best F1). Other pairs need recalibration.
    * ``fast_detectgpt``: analytic sampling discrepancy (reference = base model,
      scoring = instruct model). HIGHER = more likely AI. No universal threshold.

    The Fast-DetectGPT authors report Llama-3-8B / Llama-3-8B-Instruct beats the
    falcon-7b pair (2026-01 note in their README); pass those names to switch.
    Both models must share a tokenizer.
    """

    def __init__(self, base: str = "tiiuae/falcon-7b", instruct: str = "tiiuae/falcon-7b-instruct",
                 device: Optional[str] = None, max_tokens: int = 512, batch_size: int = 4,
                 dtype: str = "bfloat16"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = _device(device)
        self.max_tokens = max_tokens
        self.batch_size = batch_size
        td = getattr(torch, dtype) if self.device != "cpu" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(base)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"
        self.base = AutoModelForCausalLM.from_pretrained(base, torch_dtype=td).to(self.device).eval()
        self.instruct = AutoModelForCausalLM.from_pretrained(instruct, torch_dtype=td).to(self.device).eval()

    def score(self, texts: Sequence[str]) -> list[dict]:
        torch = self.torch
        F = torch.nn.functional
        results: list[dict] = []
        for i in range(0, len(texts), self.batch_size):
            batch = [t or "" for t in texts[i:i + self.batch_size]]
            enc = self.tokenizer(batch, return_tensors="pt", padding=True, truncation=True,
                                 max_length=self.max_tokens, return_token_type_ids=False).to(self.device)
            with torch.no_grad():
                lb = self.base(**enc).logits[:, :-1, :].float()
                li = self.instruct(**enc).logits[:, :-1, :].float()
            vocab = min(lb.size(-1), li.size(-1))
            lb, li = lb[..., :vocab], li[..., :vocab]
            labels = enc["input_ids"][:, 1:]
            mask = enc["attention_mask"][:, 1:].float()
            ntok = mask.sum(1).clamp(min=1)

            lp_i = F.log_softmax(li, dim=-1)
            p_b = F.softmax(lb, dim=-1)

            # Binoculars
            ll_i = lp_i.gather(-1, labels.unsqueeze(-1)).squeeze(-1)       # log p_instruct(x_t)
            log_ppl = (-ll_i * mask).sum(1) / ntok
            x_ent = -(p_b * lp_i).sum(-1)                                   # H(p_base, p_instruct)
            x_ppl = (x_ent * mask).sum(1) / ntok
            bino = (log_ppl / x_ppl)

            # Fast-DetectGPT (analytic): reference = base, scoring = instruct
            mean_ref = (p_b * lp_i).sum(-1)
            var_ref = (p_b * lp_i.square()).sum(-1) - mean_ref.square()
            fdg = ((ll_i * mask).sum(1) - (mean_ref * mask).sum(1)) / (var_ref * mask).sum(1).clamp(min=1e-9).sqrt()

            for b, f, n in zip(bino.cpu().tolist(), fdg.cpu().tolist(), ntok.cpu().tolist()):
                results.append({"binoculars": b, "fast_detectgpt": f, "n_tokens": int(n)})
        return results
