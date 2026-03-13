"""
Acme Communications - Dialogue Summarization Proof-of-Concept (SAMSum)

Implements:
1) Dataset exploration + preprocessing
2) BERT-based encoder-decoder summarization (free Hugging Face models)
3) Autoregressive GPT-2 summarization fine-tuning (prompted with TL;DR)
4) Optional: ChatGPT-style baseline via OpenAI Responses API (inference only)
5) Evaluation with ROUGE + qualitative inspection + plots + report artifacts

References:
- SAMSum dataset: https://huggingface.co/datasets/knkarthick/samsum
- EncoderDecoderModel docs: https://huggingface.co/docs/transformers/en/model_doc/encoder-decoder
- Hugging Face evaluate ROUGE: https://huggingface.co/docs/evaluate/en/package_reference/loading_methods
- OpenAI Responses API: https://platform.openai.com/docs/api-reference/responses/create
"""

from __future__ import annotations

import os
import json
import random
import argparse
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from tqdm import tqdm

from datasets import load_dataset, DatasetDict
import evaluate

import matplotlib.pyplot as plt

from transformers import (
    set_seed,
    AutoTokenizer,
    EncoderDecoderModel,
    AutoModel,
    AutoConfig,
    GPT2LMHeadModel,
    get_linear_schedule_with_warmup,
)

# -----------------------------
# Utilities
# -----------------------------

def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def basic_text_stats(texts: List[str]) -> Dict[str, float]:
    lengths = [len(t.split()) for t in texts]
    return {
        "count": float(len(lengths)),
        "mean_words": float(np.mean(lengths)) if lengths else 0.0,
        "p50_words": float(np.percentile(lengths, 50)) if lengths else 0.0,
        "p90_words": float(np.percentile(lengths, 90)) if lengths else 0.0,
        "max_words": float(np.max(lengths)) if lengths else 0.0,
    }


def save_json(obj: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def format_dialogue(dialogue: str) -> str:
    return " ".join(dialogue.strip().split())


# -----------------------------
# Step 1: Dataset Exploration & Preparation
# -----------------------------

def load_samsum_subset(
    train_size: int,
    val_size: int,
    seed: int,
) -> DatasetDict:
    """
    Loads SAMSum and samples a subset for fast iteration.

    SAMSum includes train/validation/test splits.
    We create our own train/val subset from the official train split for a quick POC.
    """
    ds = load_dataset("knkarthick/samsum")
    train_ds = ds["train"].shuffle(seed=seed)

    train_subset = train_ds.select(range(min(train_size, len(train_ds))))
    remaining = train_ds.select(
        range(min(train_size, len(train_ds)), min(train_size + val_size, len(train_ds)))
    )
    val_subset = remaining

    return DatasetDict(train=train_subset, validation=val_subset)


def explore_dataset(ds: DatasetDict, outputs_dir: str) -> None:
    """
    Writes dataset exploration artifacts:
    - schema/columns
    - basic text length stats
    - a few examples
    """
    ensure_dir(outputs_dir)

    train = ds["train"]
    val = ds["validation"]

    schema = {
        "train_features": str(train.features),
        "validation_features": str(val.features),
        "train_rows": len(train),
        "validation_rows": len(val),
        "columns": train.column_names,
    }

    train_dialogues = [format_dialogue(x["dialogue"]) for x in train]
    train_summaries = [x["summary"].strip() for x in train]

    val_dialogues = [format_dialogue(x["dialogue"]) for x in val]
    val_summaries = [x["summary"].strip() for x in val]

    stats = {
        "train_dialogue_stats": basic_text_stats(train_dialogues),
        "train_summary_stats": basic_text_stats(train_summaries),
        "val_dialogue_stats": basic_text_stats(val_dialogues),
        "val_summary_stats": basic_text_stats(val_summaries),
    }

    examples = {
        "train_examples": [train[i] for i in range(min(3, len(train)))],
        "val_examples": [val[i] for i in range(min(3, len(val)))],
    }

    save_json(schema, os.path.join(outputs_dir, "dataset_schema.json"))
    save_json(stats, os.path.join(outputs_dir, "dataset_stats.json"))
    save_json(examples, os.path.join(outputs_dir, "dataset_examples.json"))


# -----------------------------
# Tokenization + Collators
# -----------------------------

class Seq2SeqCollator:
    """
    Pads encoder inputs and decoder labels for encoder-decoder models.
    """
    def __init__(self, tokenizer, label_pad_token_id: int = -100):
        self.tokenizer = tokenizer
        self.label_pad_token_id = label_pad_token_id

    def __call__(self, features: List[Dict]) -> Dict[str, torch.Tensor]:
        input_features = [{"input_ids": f["input_ids"], "attention_mask": f["attention_mask"]} for f in features]
        label_features = [{"input_ids": f["labels"]} for f in features]

        batch = self.tokenizer.pad(
            input_features,
            padding=True,
            return_tensors="pt",
        )
        labels_batch = self.tokenizer.pad(
            label_features,
            padding=True,
            return_tensors="pt",
        )

        labels = labels_batch["input_ids"]
        labels[labels == self.tokenizer.pad_token_id] = self.label_pad_token_id

        batch["labels"] = labels
        return batch


class GPT2SummCollator:
    """
    Pads inputs for GPT-2 causal LM training.
    Uses labels (from preprocessing) and masks padding.
    """
    def __init__(self, tokenizer, label_pad_token_id: int = -100):
        self.tokenizer = tokenizer
        self.label_pad_token_id = label_pad_token_id

    def __call__(self, features: List[Dict]) -> Dict[str, torch.Tensor]:
        batch = self.tokenizer.pad(
            [{"input_ids": f["input_ids"], "attention_mask": f["attention_mask"]} for f in features],
            padding=True,
            return_tensors="pt",
        )
        # labels come from preprocessing and are already masked for prompt
        labels = self.tokenizer.pad(
            [{"input_ids": f["labels"]} for f in features],
            padding=True,
            return_tensors="pt",
        )["input_ids"]
        labels[labels == self.tokenizer.pad_token_id] = self.label_pad_token_id
        batch["labels"] = labels
        return batch


def preprocess_for_seq2seq(
    ds: DatasetDict,
    tokenizer,
    max_input_len: int,
    max_target_len: int,
) -> DatasetDict:
    def _map(batch):
        dialogues = [format_dialogue(x) for x in batch["dialogue"]]
        summaries = [s.strip() for s in batch["summary"]]

        model_inputs = tokenizer(
            dialogues,
            max_length=max_input_len,
            truncation=True,
        )
        with tokenizer.as_target_tokenizer():
            labels = tokenizer(
                summaries,
                max_length=max_target_len,
                truncation=True,
            )

        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    return ds.map(_map, batched=True, remove_columns=ds["train"].column_names)


def preprocess_for_gpt2(
    ds: DatasetDict,
    tokenizer,
    max_len: int,
) -> DatasetDict:
    """
    GPT-2 summarization POC:
      prompt = "Dialogue: ... TL;DR:"
      full = prompt + gold_summary
    We mask the prompt tokens (-100) so loss focuses on the summary completion.
    """
    def _map(batch):
        dialogues = [format_dialogue(x) for x in batch["dialogue"]]
        summaries = [s.strip() for s in batch["summary"]]

        prompts = [f"Dialogue:\n{d}\n\nTL;DR:" for d in dialogues]
        full_text = [p + " " + s for p, s in zip(prompts, summaries)]

        enc = tokenizer(full_text, max_length=max_len, truncation=True)

        masked_labels = []
        for p, ids in zip(prompts, enc["input_ids"]):
            p_ids = tokenizer(p, add_special_tokens=False)["input_ids"]
            labels = ids.copy()
            cut = min(len(p_ids), len(labels))
            for i in range(cut):
                labels[i] = -100
            masked_labels.append(labels)

        enc["labels"] = masked_labels
        return enc

    return ds.map(_map, batched=True, remove_columns=ds["train"].column_names)


# -----------------------------
# Step 2: Model Architectures
# -----------------------------

def build_bert2bert_encoder_decoder(
    encoder_name: str = "bert-base-uncased",
    decoder_name: str = "bert-base-uncased",
) -> Tuple[EncoderDecoderModel, any]:
    """
    EncoderDecoderModel with BERT encoder and BERT decoder (configured with cross-attention).
    Free models, good for demonstrating feasibility; not SOTA for summarization.
    """
    tokenizer = AutoTokenizer.from_pretrained(encoder_name)

    encoder = AutoModel.from_pretrained(encoder_name)

    dec_config = AutoConfig.from_pretrained(decoder_name)
    dec_config.is_decoder = True
    dec_config.add_cross_attention = True
    decoder = AutoModel.from_pretrained(decoder_name, config=dec_config)

    model = EncoderDecoderModel(encoder=encoder, decoder=decoder)

    # Generation settings
    model.config.decoder_start_token_id = tokenizer.cls_token_id
    model.config.eos_token_id = tokenizer.sep_token_id
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.vocab_size = model.config.decoder.vocab_size

    return model, tokenizer


def build_gpt2_autoregressive(
    model_name: str = "gpt2",
) -> Tuple[GPT2LMHeadModel, any]:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = GPT2LMHeadModel.from_pretrained(model_name)
    model.resize_token_embeddings(len(tokenizer))
    return model, tokenizer


# -----------------------------
# Step 3: Training & Optimization
# -----------------------------

def rouge_eval(preds: List[str], refs: List[str]) -> Dict[str, float]:
    rouge = evaluate.load("rouge")
    scores = rouge.compute(predictions=preds, references=refs, use_stemmer=True)
    return {k: float(v) for k, v in scores.items()}


def generate_summaries_seq2seq(
    model,
    tokenizer,
    dialogues: List[str],
    device: torch.device,
    max_input_len: int,
    gen_max_new_tokens: int,
    num_beams: int,
) -> List[str]:
    model.eval()
    outs = []
    with torch.no_grad():
        for d in dialogues:
            enc = tokenizer(
                format_dialogue(d),
                return_tensors="pt",
                truncation=True,
                max_length=max_input_len,
            ).to(device)
            gen = model.generate(
                **enc,
                max_new_tokens=gen_max_new_tokens,
                num_beams=num_beams,
                early_stopping=True,
                no_repeat_ngram_size=3,
            )
            outs.append(tokenizer.decode(gen[0], skip_special_tokens=True).strip())
    return outs


def generate_summaries_gpt2(
    model,
    tokenizer,
    dialogues: List[str],
    device: torch.device,
    max_input_len: int,
    gen_max_new_tokens: int,
    num_beams: int,
) -> List[str]:
    model.eval()
    outs = []
    with torch.no_grad():
        for d in dialogues:
            prompt = f"Dialogue:\n{format_dialogue(d)}\n\nTL;DR:"
            enc = tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=max_input_len,
            ).to(device)
            gen = model.generate(
                **enc,
                max_new_tokens=gen_max_new_tokens,
                num_beams=num_beams,
                early_stopping=True,
                no_repeat_ngram_size=3,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            text = tokenizer.decode(gen[0], skip_special_tokens=True)
            if "TL;DR:" in text:
                text = text.split("TL;DR:", 1)[1]
            outs.append(text.strip())
    return outs


class EarlyStopper:
    def __init__(self, patience: int, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best = None
        self.bad_epochs = 0

    def step(self, metric_value: float) -> bool:
        if self.best is None or metric_value > self.best + self.min_delta:
            self.best = metric_value
            self.bad_epochs = 0
            return False
        self.bad_epochs += 1
        return self.bad_epochs >= self.patience


def train_seq2seq_with_raw_eval(
    model,
    tokenizer,
    ds_tok: DatasetDict,
    ds_raw: DatasetDict,
    device: torch.device,
    out_dir: str,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    warmup_ratio: float,
    max_grad_norm: float,
    eval_every_steps: int,
    max_train_steps: Optional[int],
    max_input_len: int,
    gen_max_new_tokens: int,
    num_beams: int,
    early_stop_patience: int,
    eval_samples: int = 200,
) -> Dict[str, List[float]]:

    ensure_dir(out_dir)
    ckpt_dir = os.path.join(out_dir, "checkpoints")
    ensure_dir(ckpt_dir)

    collator = Seq2SeqCollator(tokenizer)
    train_loader = DataLoader(ds_tok["train"], batch_size=batch_size, shuffle=True, collate_fn=collator)

    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    total_steps = epochs * len(train_loader)
    if max_train_steps is not None:
        total_steps = min(total_steps, max_train_steps)

    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    history = {"train_loss": [], "val_rouge1": [], "val_rouge2": [], "val_rougeL": []}
    stopper = EarlyStopper(patience=early_stop_patience)

    global_step = 0
    running_loss = 0.0
    model.train()

    eval_n = min(eval_samples, len(ds_raw["validation"]))
    eval_dialogues = [ds_raw["validation"][i]["dialogue"] for i in range(eval_n)]
    eval_refs = [ds_raw["validation"][i]["summary"] for i in range(eval_n)]

    pbar = tqdm(total=total_steps, desc="Training (seq2seq)")
    for _epoch in range(epochs):
        for batch in train_loader:
            if max_train_steps is not None and global_step >= max_train_steps:
                break

            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            running_loss += loss.item()
            global_step += 1
            pbar.update(1)

            if global_step % eval_every_steps == 0 or global_step == total_steps:
                avg_loss = running_loss / max(1, eval_every_steps)
                running_loss = 0.0

                preds = generate_summaries_seq2seq(
                    model=model,
                    tokenizer=tokenizer,
                    dialogues=eval_dialogues,
                    device=device,
                    max_input_len=max_input_len,
                    gen_max_new_tokens=gen_max_new_tokens,
                    num_beams=num_beams,
                )
                scores = rouge_eval(preds, eval_refs)

                history["train_loss"].append(avg_loss)
                history["val_rouge1"].append(scores.get("rouge1", 0.0))
                history["val_rouge2"].append(scores.get("rouge2", 0.0))
                history["val_rougeL"].append(scores.get("rougeL", 0.0))

                ckpt_path = os.path.join(ckpt_dir, f"step_{global_step}.pt")
                torch.save({"model_state": model.state_dict(), "step": global_step, "scores": scores}, ckpt_path)

                if stopper.step(scores.get("rougeL", 0.0)):
                    pbar.close()
                    return history

        if max_train_steps is not None and global_step >= max_train_steps:
            break

    pbar.close()
    return history


def train_gpt2(
    model,
    tokenizer,
    ds_tok: DatasetDict,
    ds_raw: DatasetDict,
    device: torch.device,
    out_dir: str,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    warmup_ratio: float,
    max_grad_norm: float,
    eval_every_steps: int,
    max_train_steps: Optional[int],
    max_input_len: int,
    gen_max_new_tokens: int,
    num_beams: int,
    early_stop_patience: int,
    eval_samples: int = 200,
) -> Dict[str, List[float]]:

    ensure_dir(out_dir)
    ckpt_dir = os.path.join(out_dir, "checkpoints")
    ensure_dir(ckpt_dir)

    collator = GPT2SummCollator(tokenizer)
    train_loader = DataLoader(ds_tok["train"], batch_size=batch_size, shuffle=True, collate_fn=collator)

    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    total_steps = epochs * len(train_loader)
    if max_train_steps is not None:
        total_steps = min(total_steps, max_train_steps)

    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    history = {"train_loss": [], "val_rouge1": [], "val_rouge2": [], "val_rougeL": []}
    stopper = EarlyStopper(patience=early_stop_patience)

    global_step = 0
    running_loss = 0.0
    model.train()

    eval_n = min(eval_samples, len(ds_raw["validation"]))
    eval_dialogues = [ds_raw["validation"][i]["dialogue"] for i in range(eval_n)]
    eval_refs = [ds_raw["validation"][i]["summary"] for i in range(eval_n)]

    pbar = tqdm(total=total_steps, desc="Training (gpt2)")
    for _epoch in range(epochs):
        for batch in train_loader:
            if max_train_steps is not None and global_step >= max_train_steps:
                break

            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            running_loss += loss.item()
            global_step += 1
            pbar.update(1)

            if global_step % eval_every_steps == 0 or global_step == total_steps:
                avg_loss = running_loss / max(1, eval_every_steps)
                running_loss = 0.0

                preds = generate_summaries_gpt2(
                    model=model,
                    tokenizer=tokenizer,
                    dialogues=eval_dialogues,
                    device=device,
                    max_input_len=max_input_len,
                    gen_max_new_tokens=gen_max_new_tokens,
                    num_beams=num_beams,
                )
                scores = rouge_eval(preds, eval_refs)

                history["train_loss"].append(avg_loss)
                history["val_rouge1"].append(scores.get("rouge1", 0.0))
                history["val_rouge2"].append(scores.get("rouge2", 0.0))
                history["val_rougeL"].append(scores.get("rougeL", 0.0))

                ckpt_path = os.path.join(ckpt_dir, f"step_{global_step}.pt")
                torch.save({"model_state": model.state_dict(), "step": global_step, "scores": scores}, ckpt_path)

                if stopper.step(scores.get("rougeL", 0.0)):
                    pbar.close()
                    return history

        if max_train_steps is not None and global_step >= max_train_steps:
            break

    pbar.close()
    return history


# -----------------------------
# Step 4: Evaluation & Analysis Helpers
# -----------------------------

def qualitative_report(
    model_name: str,
    dialogues: List[str],
    preds: List[str],
    refs: List[str],
    out_path: str,
    n: int = 10,
) -> None:
    rows = []
    for i in range(min(n, len(dialogues))):
        rows.append({
            "model": model_name,
            "dialogue": dialogues[i],
            "prediction": preds[i],
            "reference": refs[i],
        })
    pd.DataFrame(rows).to_csv(out_path, index=False)


def analyze_failure_modes(preds: List[str], refs: List[str]) -> Dict[str, float]:
    too_short = 0
    too_long = 0

    for p, r in zip(preds, refs):
        p_words = p.split()
        r_words = r.split()
        if len(p_words) < max(5, 0.3 * len(r_words)):
            too_short += 1
        if len(r_words) > 0 and len(p_words) > 2.5 * len(r_words):
            too_long += 1

    n = max(1, len(preds))
    return {
        "pct_too_short": too_short / n,
        "pct_too_long": too_long / n,
    }


def plot_training(history: Dict[str, List[float]], title: str, out_path: str) -> None:
    ensure_dir(os.path.dirname(out_path))
    plt.figure()
    if history.get("train_loss"):
        plt.plot(history["train_loss"], label="train_loss")
    if history.get("val_rougeL"):
        plt.plot(history["val_rougeL"], label="val_rougeL")
    plt.title(title)
    plt.xlabel("eval checkpoints")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


# -----------------------------
# Optional: OpenAI baseline (inference only)
# -----------------------------

def openai_summarize_dialogues(
    dialogues: List[str],
    model: str = "gpt-4.1-mini",
    max_output_tokens: int = 180,
) -> List[str]:
    """
    OPTIONAL baseline. Requires:
      pip install openai
      export OPENAI_API_KEY=...
    """
    from openai import OpenAI
    client = OpenAI()

    outs = []
    for d in dialogues:
        prompt = (
            "Summarize the following group chat conversation. "
            "Be concise and capture key decisions, plans, and named people.\n\n"
            f"Conversation:\n{format_dialogue(d)}"
        )
        resp = client.responses.create(
            model=model,
            input=prompt,
            max_output_tokens=max_output_tokens,
        )
        outs.append(resp.output_text.strip())
    return outs


# -----------------------------
# Main
# -----------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs_dir", type=str, default="outputs")
    parser.add_argument("--seed", type=int, default=42)

    # subset sizes for POC
    parser.add_argument("--train_size", type=int, default=2000)
    parser.add_argument("--val_size", type=int, default=500)

    # model choice
    parser.add_argument("--run_bert2bert", action="store_true")
    parser.add_argument("--run_gpt2", action="store_true")
    parser.add_argument("--run_openai_baseline", action="store_true")

    # training params
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.06)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--eval_every_steps", type=int, default=200)
    parser.add_argument("--max_train_steps", type=int, default=800)  # cap for quick POC
    parser.add_argument("--early_stop_patience", type=int, default=3)

    # tokenization/generation
    parser.add_argument("--max_input_len", type=int, default=256)
    parser.add_argument("--max_target_len", type=int, default=64)
    parser.add_argument("--gen_max_new_tokens", type=int, default=64)
    parser.add_argument("--num_beams", type=int, default=4)

    # GPT2 token length (prompt+summary)
    parser.add_argument("--gpt2_max_len", type=int, default=320)

    args = parser.parse_args()

    set_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = pick_device()
    ensure_dir(args.outputs_dir)

    # 1) Load + explore
    ds_raw = load_samsum_subset(args.train_size, args.val_size, args.seed)
    explore_dir = os.path.join(args.outputs_dir, "exploration")
    explore_dataset(ds_raw, explore_dir)

    model_results = {}

    # Shared evaluation slice
    eval_n = min(200, len(ds_raw["validation"]))
    eval_dialogues = [ds_raw["validation"][i]["dialogue"] for i in range(eval_n)]
    eval_refs = [ds_raw["validation"][i]["summary"] for i in range(eval_n)]

    # 2) BERT2BERT encoder-decoder
    if args.run_bert2bert:
        model, tokenizer = build_bert2bert_encoder_decoder()
        ds_tok = preprocess_for_seq2seq(ds_raw, tokenizer, args.max_input_len, args.max_target_len)

        out_dir = os.path.join(args.outputs_dir, "bert2bert")
        history = train_seq2seq_with_raw_eval(
            model=model,
            tokenizer=tokenizer,
            ds_tok=ds_tok,
            ds_raw=ds_raw,
            device=device,
            out_dir=out_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            warmup_ratio=args.warmup_ratio,
            max_grad_norm=args.max_grad_norm,
            eval_every_steps=args.eval_every_steps,
            max_train_steps=args.max_train_steps,
            max_input_len=args.max_input_len,
            gen_max_new_tokens=args.gen_max_new_tokens,
            num_beams=args.num_beams,
            early_stop_patience=args.early_stop_patience,
            eval_samples=eval_n,
        )

        preds = generate_summaries_seq2seq(
            model=model,
            tokenizer=tokenizer,
            dialogues=eval_dialogues,
            device=device,
            max_input_len=args.max_input_len,
            gen_max_new_tokens=args.gen_max_new_tokens,
            num_beams=args.num_beams,
        )
        scores = rouge_eval(preds, eval_refs)
        failures = analyze_failure_modes(preds, eval_refs)

        ensure_dir(out_dir)
        qualitative_report(
            model_name="bert2bert",
            dialogues=eval_dialogues,
            preds=preds,
            refs=eval_refs,
            out_path=os.path.join(out_dir, "qualitative_samples.csv"),
            n=20,
        )
        plot_training(history, "BERT2BERT training", os.path.join(out_dir, "plots", "training.png"))

        save_json({"history": history, "rouge": scores, "failure_modes": failures}, os.path.join(out_dir, "results.json"))
        model_results["BERT2BERT"] = {"rouge": scores, "failure_modes": failures}

    # 3) GPT-2 autoregressive
    if args.run_gpt2:
        model, tokenizer = build_gpt2_autoregressive("gpt2")
        ds_tok = preprocess_for_gpt2(ds_raw, tokenizer, max_len=args.gpt2_max_len)

        out_dir = os.path.join(args.outputs_dir, "gpt2")
        history = train_gpt2(
            model=model,
            tokenizer=tokenizer,
            ds_tok=ds_tok,
            ds_raw=ds_raw,
            device=device,
            out_dir=out_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            warmup_ratio=args.warmup_ratio,
            max_grad_norm=args.max_grad_norm,
            eval_every_steps=args.eval_every_steps,
            max_train_steps=args.max_train_steps,
            max_input_len=args.max_input_len,
            gen_max_new_tokens=args.gen_max_new_tokens,
            num_beams=args.num_beams,
            early_stop_patience=args.early_stop_patience,
            eval_samples=eval_n,
        )

        preds = generate_summaries_gpt2(
            model=model,
            tokenizer=tokenizer,
            dialogues=eval_dialogues,
            device=device,
            max_input_len=args.max_input_len,
            gen_max_new_tokens=args.gen_max_new_tokens,
            num_beams=args.num_beams,
        )
        scores = rouge_eval(preds, eval_refs)
        failures = analyze_failure_modes(preds, eval_refs)

        ensure_dir(out_dir)
        qualitative_report(
            model_name="gpt2_tldr",
            dialogues=eval_dialogues,
            preds=preds,
            refs=eval_refs,
            out_path=os.path.join(out_dir, "qualitative_samples.csv"),
            n=20,
        )
        plot_training(history, "GPT-2 TL;DR training", os.path.join(out_dir, "plots", "training.png"))

        save_json({"history": history, "rouge": scores, "failure_modes": failures}, os.path.join(out_dir, "results.json"))
        model_results["GPT-2 (TL;DR)"] = {"rouge": scores, "failure_modes": failures}

    # 4) Optional OpenAI baseline (inference only)
    if args.run_openai_baseline:
        out_dir = os.path.join(args.outputs_dir, "openai_baseline")
        ensure_dir(out_dir)
        preds = openai_summarize_dialogues(eval_dialogues)
        scores = rouge_eval(preds, eval_refs)
        failures = analyze_failure_modes(preds, eval_refs)
        qualitative_report(
            model_name="openai_baseline",
            dialogues=eval_dialogues,
            preds=preds,
            refs=eval_refs,
            out_path=os.path.join(out_dir, "qualitative_samples.csv"),
            n=20,
        )
        save_json({"rouge": scores, "failure_modes": failures}, os.path.join(out_dir, "results.json"))
        model_results["OpenAI baseline"] = {"rouge": scores, "failure_modes": failures}

    # Write a compact markdown summary
    report_dir = os.path.join(args.outputs_dir, "reports")
    ensure_dir(report_dir)
    stats_path = os.path.join(explore_dir, "dataset_stats.json")
    try:
        with open(stats_path, "r", encoding="utf-8") as f:
            stats = json.load(f)
    except Exception:
        stats = {}

    lines = []
    lines.append("# Acme Dialogue Summarization POC (SAMSum)\n")
    if stats:
        lines.append("## Dataset snapshot\n")
        lines.append(f"- Train dialogue mean words: {stats['train_dialogue_stats']['mean_words']:.1f}\n")
        lines.append(f"- Train summary mean words: {stats['train_summary_stats']['mean_words']:.1f}\n")
        lines.append(f"- Val dialogue mean words: {stats['val_dialogue_stats']['mean_words']:.1f}\n")
        lines.append(f"- Val summary mean words: {stats['val_summary_stats']['mean_words']:.1f}\n")

    lines.append("\n## Model results (ROUGE)\n")
    for name, res in model_results.items():
        scores = res["rouge"]
        lines.append(f"### {name}\n")
        lines.append(f"- rouge1: {scores.get('rouge1', 0.0):.4f}\n")
        lines.append(f"- rouge2: {scores.get('rouge2', 0.0):.4f}\n")
        lines.append(f"- rougeL: {scores.get('rougeL', 0.0):.4f}\n")
        lines.append(f"- failure modes: {json.dumps(res.get('failure_modes', {}))}\n")

    lines.append("\n## Business value notes\n")
    lines.append("- Summaries reduce catch-up time and message scrolling.\n")
    lines.append("- Enables “highlights” view and searchable recap cards.\n")
    lines.append("- Foundation for action extraction (tasks, decisions, owners).\n")

    with open(os.path.join(report_dir, "POC_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    # Slide outline
    slide_outline = {
        "slides": [
            {"title": "Problem", "bullets": [
                "Group chats produce information overload",
                "Users miss decisions, action items, and key context after time away",
                "Goal: concise summaries that preserve essential details"
            ]},
            {"title": "Approach", "bullets": [
                "Dataset: SAMSum (messenger-like dialogues + human summaries)",
                "Models: (1) BERT encoder-decoder (2) GPT-2 autoregressive TL;DR",
                "Evaluation: ROUGE + qualitative review"
            ]},
            {"title": "Results", "bullets": [
                "ROUGE-1/2/L on validation subset",
                "Examples: generated vs reference",
                "Observed failure patterns (too short, missing entities, etc.)"
            ]},
            {"title": "Product integration", "bullets": [
                "Conversation recap button after inactivity",
                "Pinned summary at top of thread",
                "Weekly digest summaries",
                "Admin controls + safety filters"
            ]},
            {"title": "Next steps", "bullets": [
                "Try stronger seq2seq model (BART/T5) for higher quality",
                "Train with larger subset + longer context handling",
                "Add action-item extraction + decision tracking",
                "Human eval + A/B test for engagement uplift"
            ]},
        ]
    }
    save_json(slide_outline, os.path.join(report_dir, "slide_outline.json"))

    print("\nDone.")
    print(f"Artifacts written to: {args.outputs_dir}")
    print("Key files:")
    print(f"- {explore_dir}/dataset_stats.json")
    print(f"- {report_dir}/POC_summary.md")
    print(f"- {report_dir}/slide_outline.json")


if __name__ == "__main__":
    main()
