#!/usr/bin/env python3
from __future__ import annotations

"""P2.42 外部模型适配器：把 RiNALMo(micro/mega/giga)/NucleicBERT 包成 RNA-Sc 编码器接口。

求解器（p2_43/p2_58）依赖两个接口：
  enc(x, return_all_hiddens=True) -> (logits, loss, hiddens)，hiddens[li] 为 [B, nt, d]（去特殊 token）；
  enc.blocks[li] 为第 li 个 transformer block（可单独 requires_grad / state_dict）。
本适配器用 forward hook 捕获每个 block 的**原始输出（最终 LN 之前）**，与 RNA-Sc model.py
`hiddens.append(x)`（ln_f 之前）约定逐字一致；特殊 token 剥离后位置与 ACGU ids 对齐。
RiNALMo/NucleicBERT 均 [CLS]+seq+[SEP] -> 剥 [1:-1]；RNA-Sc 仅前置 CLS -> 剥 [1:]。
块输出：RiNALMo 为 Tensor；NucleicBERT TransformerBlock 为 (x, attn) 取 out[0]。
forward 仅支持 B=1（求解器逐序列前向），避免 padding 与剥离错位。
"""

import glob
import hashlib
from pathlib import Path

import torch
import torch.nn as nn

ALPHABET = "ACGU"
HF_HOME = Path("/root/hf_home")

# model_key -> (family, snapshot_glob, weight_file, n_layers, hidden_dim)
RINALMO = {
    "RiNALMo-micro": ("rinalmo-micro", 12, 480),
    "RiNALMo-mega": ("rinalmo-mega", 30, 640),
    "RiNALMo-giga": ("rinalmo-giga", 33, 1280),
}
NUCLEICBERT = "NucleicBERT"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rinalmo_snapshot(name: str) -> Path:
    hits = sorted(glob.glob(str(HF_HOME / "hub" / f"models--multimolecule--{name}" / "snapshots" / "*")))
    if not hits:
        raise FileNotFoundError(f"RiNALMo snapshot missing: {name}")
    return Path(hits[0])


class ExternalEncoder(nn.Module):
    def __init__(self, backbone, tokenizer, blocks, style: str):
        super().__init__()
        self.backbone = backbone
        self.blocks = blocks          # ModuleList，与 backbone 内同一组对象
        self.tok = tokenizer
        self.style = style            # "rinalmo" | "nucleicbert"

    def _capture(self, ids):
        cap: dict[int, torch.Tensor] = {}

        def mk(i):
            def hook(mod, inp, out):
                cap[i] = out[0] if isinstance(out, (tuple, list)) else out
            return hook

        hooks = [blk.register_forward_hook(mk(i)) for i, blk in enumerate(self.blocks)]
        seqs = ["".join(ALPHABET[int(t)] for t in row) for row in ids]
        batch = self.tok(seqs, padding=True, truncation=False, return_tensors="pt")
        dev = ids.device
        batch = {k: v.to(dev) for k, v in batch.items()}

        def run():
            if self.style == "rinalmo":
                self.backbone(**batch)
            else:
                self.backbone(batch["input_ids"])

        try:
            if torch.is_grad_enabled():
                run()
            else:
                with torch.no_grad():
                    run()
        finally:
            for h in hooks:
                h.remove()
        if len(cap) != len(self.blocks):
            raise RuntimeError(f"hook capture incomplete: {len(cap)}/{len(self.blocks)}")
        # [CLS] + seq + [SEP] -> 剥首尾；B=1 无 padding
        return [cap[i][:, 1:-1, :] for i in range(len(self.blocks))]

    def forward(self, ids, targets=None, return_all_hiddens: bool = False):
        if ids.dim() != 2 or ids.shape[0] != 1:
            raise RuntimeError("ExternalEncoder.forward requires B=1 ids [1, nt]")
        hiddens = self._capture(ids)
        if return_all_hiddens:
            return None, None, hiddens
        return None, None

    @property
    def n_layers(self) -> int:
        return len(self.blocks)


def load_external(model_key: str, device: str):
    """返回 (enc, weight_sha, top4_layers)。top4=相对深度末四层 [L-4..L-1]。"""
    if model_key in RINALMO:
        name, n_layers, dim = RINALMO[model_key]
        from multimolecule import RnaTokenizer
        from transformers import AutoModel
        snap = _rinalmo_snapshot(name)
        tok = RnaTokenizer.from_pretrained(str(snap))
        m = AutoModel.from_pretrained(str(snap), trust_remote_code=True)
        m = m.to(device).eval()
        blocks = m.encoder.layer
        if len(blocks) != n_layers:
            raise RuntimeError(f"{model_key} n_layers {len(blocks)} != {n_layers}")
        enc = ExternalEncoder(m, tok, blocks, "rinalmo")
        wf = snap / "model.safetensors"
        if not wf.exists():
            wf = snap / "pytorch_model.bin"
        weight_sha = sha256_file(wf)
    elif model_key == NUCLEICBERT:
        import sys
        sys.path.insert(0, "/home/cunyuliu/rna-ft-eval")
        from rnafteval.models.nucleicbert_loader import load_nucleicbert, NB_CKPT_DIR
        tok, wrapper = load_nucleicbert(None, device)
        bert_enc = wrapper.m                      # BERTEncoder
        blocks = bert_enc.transformer_blocks
        enc = ExternalEncoder(bert_enc, tok, blocks, "nucleicbert")
        cks = [f for f in sorted(glob.glob(str(Path(NB_CKPT_DIR) / "*")))
               if f.endswith((".ckpt", ".pt", ".pth", ".bin"))]
        weight_sha = sha256_file(Path(cks[0]))
        n_layers = len(blocks)
    else:
        raise KeyError(f"unknown external model {model_key}")
    top4 = list(range(enc.n_layers - 4, enc.n_layers))
    return enc, weight_sha, top4


EXTERNAL_MODELS = list(RINALMO.keys()) + [NUCLEICBERT]