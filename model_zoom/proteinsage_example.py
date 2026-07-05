from transformers import AutoModelForMaskedLM, AutoTokenizer, AutoConfig, AutoModel
import torch

tokenizer  = AutoTokenizer.from_pretrained("./model_zoom/ProteinSage650", trust_remote_code=True, use_fast=True)
model = AutoModel.from_pretrained("./model_zoom/ProteinSage650", trust_remote_code=True, cache_dir="/dev/null", torch_dtype=torch.bfloat16)

if torch.cuda.is_available():
    model = model.cuda()
model.eval()

seq = 'MILMCQHFSGQFSKYFLAVSSDFCHFVFPIILVSHVNFKQMKRKGFALWNDRAVPFTQGIFTTVMILLQYLHGTGM'
print(len(seq))

output = tokenizer(seq, add_special_tokens=True, return_tensors='pt')
with torch.inference_mode():
    inputs = {"input_ids": output["input_ids"].cuda(), "attention_mask": output["attention_mask"].cuda()}
    # print(output["input_ids"])
    # print(output["input_ids"].shape)
    output_embeddings = model(**inputs, output_hidden_states=True, return_last_hidden_state=True).hidden_states[:-1, 0]
    output_attentions = model(**inputs, output_hidden_states=True, return_last_hidden_state=True).attentions # get rid of the <eos> token

print(output_embeddings.shape)
