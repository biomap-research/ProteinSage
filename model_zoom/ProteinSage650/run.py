from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

model_path = Path(__file__).resolve().parent
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, use_fast=True)
model = AutoModel.from_pretrained(
    model_path,
    trust_remote_code=True,
    cache_dir="/dev/null",
    torch_dtype=dtype,
).to(device)
model.eval()

seq = 'MILMCQHFSGQFSKYFLAVSSDFCHFVFPIILVSHVNFKQMKRKGFALWNDRAVPFTQGIFTTVMILLQYLHGTGM'
print(len(seq))

output = tokenizer(seq, add_special_tokens=True, return_tensors='pt')
inputs = {k: v.to(device) for k, v in output.items()}
with torch.inference_mode():
    # print(output["input_ids"])
    # print(output["input_ids"].shape)
    output_embeddings = model(**inputs, output_hidden_states=True, return_last_hidden_state=True).hidden_states[:-1, 0]
    output_attentions = model(**inputs, output_hidden_states=True, return_last_hidden_state=True).attentions # get rid of the <eos> token

print(output_embeddings.shape)
