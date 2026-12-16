import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELS = {
    "360M": "a10cc1512eabd3dde888204e902eca88bddb4951",
    "135M": "12fd25f77366fa6b3b4b768ec3050bf629380bac",
}
PROMPTS = {
    "code": "Write Python code with tests to {}.",
    "prose": "Explain in a few paragraphs how to {}. Include a practical example.",
    "structured": "Produce a JSON array with eight steps, each with id, task, input and output fields, to {}.",
}
TOPICS = [
    "sort records by date",
    "implement a bounded queue",
    "calculate a rolling median",
    "find shortest paths",
    "schedule a meeting",
    "estimate a percentile",
    "paginate search results",
    "validate email addresses",
    "plan a train journey",
    "convert currency amounts",
    "track inventory",
    "resize a photo",
    "model traffic flow",
    "build a prefix tree",
    "deduplicate events",
    "merge sorted lists",
]


def source(size):
    if Path(size, "model.safetensors").exists():
        return dict(pretrained_model_name_or_path=size, local_files_only=True)
    return dict(
        pretrained_model_name_or_path=f"HuggingFaceTB/SmolLM2-{size}-Instruct",
        revision=MODELS[size],
    )


@torch.inference_mode()
def main():
    torch.set_num_threads(8)
    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(**source("360M"), padding_side="left")
    draft_tokens = AutoTokenizer.from_pretrained(**source("135M"))
    if tokenizer.get_vocab() != draft_tokens.get_vocab():
        raise ValueError("Incompatible tokenizers")
    target, draft = [
        AutoModelForCausalLM.from_pretrained(
            **source(model), dtype=torch.float32, use_safetensors=True
        ).eval()
        for model in MODELS
    ]
    rows = []
    for group, template in PROMPTS.items():
        texts = [
            tokenizer.apply_chat_template(
                [dict(role="user", content=template.format(topic))],
                tokenize=False,
                add_generation_prompt=True,
            )
            for topic in TOPICS
        ]
        batch = tokenizer(
            texts, return_tensors="pt", padding=True, add_special_tokens=False
        )
        start = batch.input_ids.shape[1]
        tokens = target.generate(
            **batch,
            max_new_tokens=96,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        for i, ids in enumerate(tokens):
            original = batch.input_ids[i][batch.attention_mask[i].bool()]
            continuation = ids[start:].tolist()
            if tokenizer.eos_token_id in continuation:
                continuation = continuation[
                    : continuation.index(tokenizer.eos_token_id) + 1
                ]
            sequence = torch.cat([original, torch.tensor(continuation)])
            logits = draft(sequence[None, :-1]).logits[0, len(original) - 1 :]
            matches = logits.argmax(-1).eq(torch.tensor(continuation))
            rows.append(
                dict(
                    group=group,
                    topic=i,
                    matches="".join(map(str, matches.int().tolist())),
                    target_sha256=hashlib.sha256(
                        json.dumps(continuation).encode()
                    ).hexdigest(),
                )
            )
        print(group, len(rows), flush=True)
    Path("drafts.json").write_text(
        json.dumps(dict(models=MODELS, rows=rows), indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
