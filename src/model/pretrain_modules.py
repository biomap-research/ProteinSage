import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))
sys.path.append(str(PROJECT_ROOT / "model_zoom"))
import torch.nn as nn
import torch
import os
import mini3di
import numpy as np
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import AllChem
from src.data.protein_dataset import dynamic_pad
from transformers import AutoTokenizer, AutoModelForMaskedLM, LlamaForCausalLM, LlamaTokenizer, T5Tokenizer, T5EncoderModel, AutoModelForCausalLM, AutoModel
from src.data.esm.sdk.api import LogitsConfig
from tokenizers import Tokenizer
from vplm import TransformerForMaskedLM, TransformerConfig
from vplm import VPLMTokenizer
from peft import TaskType, get_peft_model
from peft import IA3Config, AdaLoraConfig, LoraConfig
from vplm import VPLMTokenizer


MODEL_ZOOM_PATH = str(PROJECT_ROOT / "model_zoom")

class BaseProteinModel(nn.Module):
    def __init__(self, device, **kwargs):
        super().__init__()
        self.device = device
    
    def construct_batch(self, data, batch_size, task_name=None):
        raise NotImplementedError
    
    def setup_peft(self, peft_type):
        raise NotImplementedError
    
    def get_tokenizer(self):
        raise NotImplementedError
    
    def forward(self, batch):
        raise NotImplementedError

class UtilsModel:
    def __init__(self):
        super().__init__()

    def post_process_cpu(self, batch, embeddings, attention_masks, start, ends, task_type='binary_classification'):

        # sparse return
        results = []
        for i, end in enumerate(ends):
            end = int(end.item())
            embedding = embeddings[i][start:end].cpu()
            name = batch['name'][i]
            attention_mask = attention_masks[i][start:end].cpu()
            label = torch.tensor(batch['label'][i])
            
            results.append({'name': name,
                            'embedding': embedding,
                            'attention_mask': attention_mask.bool(),
                            'label': label}  )
        return results

    def pad_data(self, data, dim=0, pad_value=0, max_length=1022):
        if data.shape[dim] < max_length:
            data = self.dynamic_pad(data, [0, max_length-data.shape[dim]], dim=dim, pad_value=pad_value)
        else:
            # start = torch.randint(0, data.shape[0]-self.max_length+1, (1,)).item()
            # start = torch.randint(0, data.shape[0]-self.max_length+1, (1,)).item()
            start = 0
            end = start + max_length
            # slice(None)， slice(start, end)
            slices = [slice(None)] * data.ndim
            slices[dim] = slice(start, end)
            data = data[tuple(slices)]  # 正确应用多维切片
        return data

    def dynamic_pad(self, tensor, pad_size, dim=0, pad_value=0):
        shape = list(tensor.shape)
        num_dims = len(shape)
        
        # padding
        pad = [0] * (2 * num_dims)
        prev_pad_size, post_pad_size = pad_size
        pad_index = 2 * (num_dims - dim - 1)
        pad[pad_index] = prev_pad_size  #  padding
        pad[pad_index + 1] = post_pad_size  # padding

        padded_tensor = F.pad(tensor, pad, mode="constant", value=pad_value)
        return padded_tensor
    
class ProteinSage650(BaseProteinModel, UtilsModel):
    def __init__(self, device, max_length=1022, model_path="ProteinSage650", **kwargs):
        super().__init__(device)
        from transformers import AutoTokenizer, AutoModelForMaskedLM
        self.tokenizer  = AutoTokenizer.from_pretrained(
            f"{MODEL_ZOOM_PATH}/{model_path}", 
            trust_remote_code=True, 
            local_files_only=True,
            use_fast=True
        )
        self.model = AutoModelForMaskedLM.from_pretrained(
            f"{MODEL_ZOOM_PATH}/{model_path}",  
            trust_remote_code=True,
            local_files_only=True
        ).to(self.device)
        self.max_length = max_length

    def get_tokenizer(self):
        return self.tokenizer

    def setup_peft(self, peft_type="lora", **kwargs):
        if peft_type == "freeze":
            for param in self.model.parameters():
                param.requires_grad = False
        else:
            if peft_type == "lora":
                lora_r, lora_alpha, lora_dropout = kwargs.get("lora_r", 8), \
                                                kwargs.get("lora_alpha", 16), \
                                                kwargs.get("lora_dropout", 0.1)
                peft_config = LoraConfig(
                                task_type=TaskType.FEATURE_EXTRACTION,
                                inference_mode=False,
                                r=lora_r,
                                lora_alpha=lora_alpha,
                                lora_dropout=lora_dropout,
                                target_modules=["query_key_value"],  # 仅调整 Attention 的 query 和 value
                )
            # self.ablang2 = get_peft_model(self.ablang2, peft_config)

            elif peft_type == "ia3":
                peft_config = IA3Config(
                    task_type=TaskType.FEATURE_EXTRACTION, 
                    target_modules=["query", "value", "dense"],  # 应用 IA³ 的模块
                    feedforward_modules=["dense"],             # 在 MLP 层加 IA³
                )

            elif peft_type == "dora":
                lora_r, lora_alpha, lora_dropout = kwargs.get("lora_r", 8), \
                                                kwargs.get("lora_alpha", 16), \
                                                kwargs.get("lora_dropout", 0.1)
                peft_config = LoraConfig(
                                task_type=TaskType.FEATURE_EXTRACTION,
                                use_dora=True,
                                inference_mode=False,
                                r=lora_r,
                                lora_alpha=lora_alpha,
                                lora_dropout=lora_dropout,
                                target_modules=["query", "value"],  # 仅调整 Attention 的 query 和 value
                )
            elif peft_type == "adalora":
                lora_r, lora_alpha, lora_dropout = kwargs.get("lora_r", 8), \
                                                kwargs.get("lora_alpha", 16), \
                                                kwargs.get("lora_dropout", 0.1) 
                peft_config = AdaLoraConfig(
                    task_type=TaskType.FEATURE_EXTRACTION,
                    r=lora_r,
                    lora_alpha=lora_alpha,
                    target_r=4,
                    init_r=12,
                    beta1=0.85, beta2=0.85,
                    tinit=200,
                    tfinal=1000,
                    deltaT=10,
                    target_modules=["query", "value"],
                )
            self.model = get_peft_model(self.model, peft_config)

    def construct_batch(self, batch):
        MAXLEN = self.max_length
        max_length_batch = min(
            max([len(self.tokenizer.encode(sample['seq'], add_special_tokens=False)) for sample in batch]) + 2, # +2 for <s> and </s>
            self.max_length + 2
        )
        result = {
            'name': [],
            'seq': [],
            'attention_mask': [],
            'label': []
        }
        for sample in batch:
            output = self.tokenizer(sample['seq'], add_special_tokens=True, return_tensors='pt')
            seq_token = output['input_ids'][0]
            attention_mask = torch.zeros(max_length_batch)
            attention_mask[:len(seq_token)] = 1
            seq_token = self.pad_data(seq_token, dim=0, max_length=max_length_batch)
            result['name'].append(sample['name'])
            result['seq'].append(seq_token)
            result['attention_mask'].append(attention_mask)
            result['label'].append(sample['label'])

        result['seq'] = torch.stack(result['seq'], dim=0).to(self.device)
        result['attention_mask'] = torch.stack(result['attention_mask'], dim=0).to(self.device)
            
        return result

    def forward(self, batch, post_process=True, task_type='binary_classification', return_prob=False, return_logits=False, **kwargs):
        attention_mask = batch['attention_mask']
        outputs = self.model(
                        batch['seq'],
                        attention_mask=batch['attention_mask'],
                        output_hidden_states=True, return_last_hidden_state=True
                    )
        if return_prob or return_logits:
            if return_prob and return_logits: return_logits = False
            if return_logits:
                return outputs.logits
            probs = F.softmax(logits, dim=-1)
            return probs
        
        embeddings = outputs.hidden_states.permute(1,0,2)
        ends = attention_mask.sum(dim=-1)-1
        start = 1
        if post_process:
            result = self.post_process_cpu(batch, embeddings, attention_mask, start, ends, task_type=task_type)
        else:
            result = embeddings
        return result

if __name__ == "__main__":
    import torch
    import sys; sys.path.append("/nfs_baoding/kubeflow-user/lingdong_2024/ProteinSage")
    sys.path.append('/nfs_baoding/kubeflow-user/lingdong_2024/ProteinSage/model_zoom')
    from src.data.esm.sdk.api import ESMProtein
    model_name = "ProteinSage650"

    if model_name == "ProteinSage650":
        model = ProteinSage650(device="cuda:0")

    logits = model.forward(batch=input_batch, return_logits=True)
    print(logits.shape)
