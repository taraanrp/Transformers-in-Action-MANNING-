"""Utilitas bersama untuk notebook Transformers in Action.

Isi: korpus ulasan film (NLTK), tokenizer BPE, dan model bahasa mungil bergaya
Llama yang dilatih dari nol di CPU. Model disimpan di folder `artifacts/`,
sehingga hanya perlu dilatih sekali.
"""
from __future__ import annotations

import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
PAD, BOS, EOS, UNK, MASK = "<pad>", "<s>", "</s>", "<unk>", "<mask>"


def tenang() -> None:
    """Mematikan bilah progres dan pesan info supaya keluaran notebook ringkas."""
    from transformers.utils import logging as hf
    hf.set_verbosity_error(); hf.disable_progress_bar()
    try:
        import datasets
        datasets.disable_progress_bars()
    except ImportError:
        pass


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def rapikan(teks: str) -> str:
    """Menghapus spasi berlebih sebelum tanda baca pada korpus NLTK."""
    t = " ".join(teks.split())
    for a, b in ((" ,", ","), (" .", "."), (" !", "!"), (" ?", "?"), (" ' ", "'"), (" ;", ";"), (" :", ":"),
                 ("( ", "("), (" )", ")")):
        t = t.replace(a, b)
    return t


def muat_ulasan(seed: int = 0):
    """Mengembalikan dict latih/val/uji berisi (teks, label); label 1 = positif.

    Pembagian 1600/200/200 selalu sama. Model bahasa hanya dilatih pada bagian latih.
    """
    import nltk
    from nltk.corpus import movie_reviews
    try:
        movie_reviews.ensure_loaded()
    except LookupError:
        nltk.download("movie_reviews", quiet=True)
    ids = list(movie_reviews.fileids())
    random.Random(seed).shuffle(ids)
    data = [(rapikan(movie_reviews.raw(f)), int(f.startswith("pos"))) for f in ids]
    return {"latih": data[:1600], "val": data[1600:1800], "uji": data[1800:]}


def ambil_tokenizer(vocab: int = 4096):
    """Tokenizer BPE yang dilatih pada data latih, dibungkus kelas Hugging Face."""
    from transformers import PreTrainedTokenizerFast
    folder = ART / "tokenizer"
    if not (folder / "tokenizer.json").exists():
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
        tok = Tokenizer(models.BPE(unk_token=UNK))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        tok.train_from_iterator([t for t, _ in muat_ulasan()["latih"]], trainers.BpeTrainer(
            vocab_size=vocab, special_tokens=[PAD, BOS, EOS, UNK, MASK],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
        PreTrainedTokenizerFast(tokenizer_object=tok, pad_token=PAD, bos_token=BOS, eos_token=EOS,
                                unk_token=UNK, mask_token=MASK, model_max_length=256,
                                clean_up_tokenization_spaces=False).save_pretrained(folder)
    return PreTrainedTokenizerFast.from_pretrained(folder)


def deret_token(tok, bagian: str = "latih") -> torch.Tensor:
    """Menggabungkan semua ulasan menjadi satu deret id token, dipisahkan </s>."""
    ids = []
    for enc in tok([t for t, _ in muat_ulasan()[bagian]], add_special_tokens=False, truncation=False,
                   max_length=None, verbose=False)["input_ids"]:
        ids += [tok.bos_token_id] + enc + [tok.eos_token_id]
    return torch.tensor(ids)


def batch_acak(deret, batch, panjang, gen=None):
    i = torch.randint(0, len(deret) - panjang - 1, (batch,), generator=gen)
    return torch.stack([deret[j:j + panjang] for j in i])


def konfig_lm(vocab_size, **ubah):
    from transformers import LlamaConfig
    k = dict(vocab_size=vocab_size, hidden_size=256, intermediate_size=640, num_hidden_layers=4,
             num_attention_heads=8, num_key_value_heads=4, max_position_embeddings=512,
             tie_word_embeddings=True, pad_token_id=0, bos_token_id=1, eos_token_id=2)
    k.update(ubah)
    return LlamaConfig(**k)


@torch.no_grad()
def perplexity(model, deret, panjang=128, maks=48):
    """exp(rata-rata cross-entropy) pada potongan berurutan tanpa tumpang tindih."""
    model.eval()
    n = min(maks, (len(deret) - 1) // panjang)
    x = torch.stack([deret[i * panjang:(i + 1) * panjang] for i in range(n)])
    rugi = [model(input_ids=b, labels=b).loss.item() for b in x.split(16)]
    return math.exp(sum(rugi) / len(rugi))


def latih_lm(model, deret, langkah, batch=32, panjang=128, lr=1.5e-3, seed=0, log=0):
    """Loop pelatihan standar: AdamW, warmup, cosine decay, gradient clipping."""
    gen = torch.Generator().manual_seed(seed)
    par = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(par, lr=lr, weight_decay=0.05, betas=(0.9, 0.95))
    pemanasan = max(1, langkah // 20)
    jadwal = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / pemanasan, 0.05 + 0.95 * 0.5 * (
        1 + math.cos(math.pi * min(1, s / langkah)))))
    riwayat, t = [], time.time()
    model.train()
    for s in range(langkah):
        x = batch_acak(deret, batch, panjang, gen)
        rugi = model(input_ids=x, labels=x).loss
        opt.zero_grad(); rugi.backward()
        torch.nn.utils.clip_grad_norm_(par, 1.0)
        opt.step(); jadwal.step(); riwayat.append(rugi.item())
        if log and (s + 1) % log == 0:
            print(f"langkah {s + 1:5d} | loss {np.mean(riwayat[-log:]):.3f} | {time.time() - t:.0f} dtk", flush=True)
    model.eval()
    return riwayat


def ambil_lm(langkah: int = 1800, log: int = 200):
    """Memuat model bahasa mungil; melatihnya dulu bila belum ada di artifacts/."""
    from transformers import LlamaForCausalLM
    tenang()
    tok, folder = ambil_tokenizer(), ART / "tiny_lm"
    if not (folder / "config.json").exists():
        set_seed(0)
        model = LlamaForCausalLM(konfig_lm(len(tok)))
        latih_lm(model, deret_token(tok), langkah, log=log)
        model.half().save_pretrained(folder)          # disimpan float16 supaya kecil
    model = LlamaForCausalLM.from_pretrained(folder, dtype=torch.float32).eval()
    return model, tok


def jumlah_parameter(model, dilatih=False):
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not dilatih)


class PengklasifikasiTeks(torch.nn.Module):
    """Encoder dua arah + mean pooling + lapis linear, memakai tubuh model bahasa mungil.

    Causal mask dilepas sehingga setiap token melihat seluruh teks (lihat Bab 3).
    """

    def __init__(self, tubuh, kelas: int = 2):
        super().__init__()
        self.tubuh = tubuh
        self.kepala = torch.nn.Linear(tubuh.config.hidden_size, kelas)

    def fitur(self, x):
        n = x.shape[1]
        ada = x != 0
        boleh = ada[:, None, None].expand(-1, 1, n, -1) | torch.eye(n, dtype=torch.bool)
        h = self.tubuh(input_ids=x, attention_mask=torch.where(boleh, 0.0, torch.finfo(torch.float32).min)).last_hidden_state
        bobot = ada[..., None].float()
        return (h * bobot).sum(1) / bobot.sum(1).clamp(min=1)

    def forward(self, x):
        return self.kepala(F.dropout(self.fitur(x), 0.1, self.training))


def sandi_teks(tok, teks, maks: int = 224):
    """Tokenisasi dengan padding kanan sepanjang teks terpanjang di batch."""
    return tok(list(teks), add_special_tokens=False, truncation=True, max_length=maks, padding=True,
               padding_side="right", return_tensors="pt")["input_ids"]


def simpan_klasifikasi(model, nama: str = "sentimen") -> None:
    ART.mkdir(exist_ok=True)
    torch.save({k: v.half() for k, v in model.state_dict().items()}, ART / f"{nama}.pt")


def muat_klasifikasi(nama: str = "sentimen"):
    from transformers import LlamaModel
    if not (ART / f"{nama}.pt").exists():
        raise FileNotFoundError("Jalankan Chapter_07.ipynb dulu untuk melatih model sentimen.")
    model = PengklasifikasiTeks(LlamaModel(konfig_lm(len(ambil_tokenizer()))))
    model.load_state_dict({k: v.float() for k, v in torch.load(ART / f"{nama}.pt", weights_only=True).items()})
    return model.eval()
