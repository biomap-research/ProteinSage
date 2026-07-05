import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT / "model_zoom"))
import torch
import torch.nn as nn
import os
import numpy as np
from tqdm import tqdm
from src.model.pretrain_modules import ProteinSage650
MODEL_ZOOM_PATH = str(PROJECT_ROOT / "model_zoom")
os.environ["TOKENIZERS_PARALLELISM"] = "true"


class PretrainModelInterface(nn.Module):
    """
    setup_model: Register the pre-trained model
    construct_batch: The input batch for building the model.
    forward: Extract the amino acid level of proteins embedding, Removed EOS, BOS in the post-processing stage.
    """

    def __init__(self, pretrain_model_name, batch_size = 64, max_length = 1022, device = 'cuda', sequence_only=False, task_type=None):
        super(PretrainModelInterface, self).__init__()
        self.pretrain_model_name = pretrain_model_name
        self.sequence_only = sequence_only
        self.batch_size = batch_size
        self.task_type = task_type
        self.device = device
        self.start, self.end = 1, -1
        self.setup_model()
        
    def setup_model(self):
        """
        Setup the pre-trained model based on the specified name.
        """
        device = 'cuda'
        if self.pretrain_model_name == 'ProteinSage77':
            self.pretrain_model = ProteinSage77(device)
        elif self.pretrain_model_name == "ProteinSage150":
            self.pretrain_model = ProteinSage150(device)
        elif self.pretrain_model_name == "ProteinSage650":
            self.pretrain_model = ProteinSage650(device)
    
    def setup_peft(self, peft_type="lora", **kwargs):
        if self.pretrain_model is None:
            raise RuntimeError("pretrained model is not initialized, please initial it first.")
        self.pretrain_model.setup_peft(
            peft_type=peft_type,
            **kwargs
        )

    @torch.no_grad()
    def inference_datasets(self, data, task_name=None):
        self.pretrain_model.eval()
        proccessed_data = []
        for i in tqdm(range(0, len(data), self.batch_size), desc='Extracting embeddings'):
            if "|" in data[0]['seq']: # PPI case
                samples_A, samples_B = [], []
                for sample in data[i:i + self.batch_size]:
                    sample_A = {key: value for key, value in sample.items() if key != 'seq'}
                    sample_B = {key: value for key, value in sample.items() if key != 'seq'}
                    sample_A['seq'] = sample['seq'].split('|')[0]
                    sample_B['seq'] = sample['seq'].split('|')[1]
                    if 'pdb_path' in sample:
                        sample_A['pdb_path'] = sample['pdb_path'].split('|')[0]
                        sample_B['pdb_path'] = sample['pdb_path'].split('|')[1]
                        sample_A['X'] = sample['X'][0]
                        sample_B['X'] = sample['X'][1]
                    samples_A.append(sample_A)
                    samples_B.append(sample_B)

                batch_A = self.pretrain_model.construct_batch(samples_A)
                batch_B = self.pretrain_model.construct_batch(samples_B)
                results_A = self.pretrain_model(batch_A, task_type=self.task_type)
                results_B = self.pretrain_model(batch_B, task_type=self.task_type)
                results = []
                for idx in range(len(results_A)):
                    result = {}
                    for key in results_A[0].keys():
                        PAD = torch.ones_like(results_A[idx]['embedding'])[:1]
                        if key == 'embedding':
                            result[key] = torch.cat([results_A[idx]['embedding'], PAD, results_B[idx]['embedding']], dim=0)
                        elif key == 'attention_mask':
                            result[key] = torch.cat([results_A[idx]['attention_mask'], torch.tensor([True]), results_B[idx]['attention_mask']], dim=0)==1
                        else:
                            result[key] = results_A[idx][key] 
                    results.append(result)
            else: # sinlge protein case
                samples = data[i:i + self.batch_size]
                batch = self.pretrain_model.construct_batch(samples)
                results = self.pretrain_model(batch, task_type=self.task_type)
                
                if samples[0].get('seq') is not None:
                    # batch_smi = self.smiles_model.construct_batch(samples)
                    for idx in range(len(samples)):
                        results[idx]['seq'] = samples[idx]['seq']
                        
            
            proccessed_data.extend(results)
            
        return proccessed_data
    
    def forward(self, data):
        if "|" in data[0]['seq']: # PPI case
            samples_A, samples_B = [], []
            for sample in data:
                sample_A = {key: value for key, value in sample.items() if key != 'seq'}
                sample_B = {key: value for key, value in sample.items() if key != 'seq'}
                sample_A['seq'] = sample['seq'].split('|')[0]
                sample_B['seq'] = sample['seq'].split('|')[1]
                samples_A.append(sample_A)
                samples_B.append(sample_B)

            batch_A = self.pretrain_model.construct_batch(samples_A)
            batch_B = self.pretrain_model.construct_batch(samples_B)
            embedding_A = self.pretrain_model(batch_A, task_type=self.task_type, post_process=False)[:,self.start:self.end,:]
            embedding_B = self.pretrain_model(batch_B, task_type=self.task_type, post_process=False)[:,self.start:self.end,:]
            bs, hidden_dim = embedding_A.shape[0], embedding_A.shape[-1]
            PAD = torch.ones((bs, 1, hidden_dim), device=embedding_A.device)
            embedding = torch.cat([embedding_A, PAD, embedding_B], dim=1).contiguous()
            labels = torch.stack(batch_A["label"]).to(embedding.device).to(embedding.dtype)
            PAD_MASK = torch.ones((bs, 1), device=embedding_A.device)
            attention_mask = torch.cat(
                [batch_A['attention_mask'][:,self.start:self.end], PAD_MASK, batch_B['attention_mask'][:,self.start:self.end]], dim=1
            )==1
        else: # sinlge protein case
            batch = self.pretrain_model.construct_batch(data)
            embedding = self.pretrain_model(batch, task_type=self.task_type, post_process=False)[:,self.start:self.end,:]
            # labels = torch.tensor(
            labels = torch.stack(batch["label"]).to(embedding.device).to(embedding.dtype)
            # )
            attention_mask = batch["attention_mask"][:,self.start:self.end]==1
        if self.task_type == "contact":
            true_length = attention_mask.shape[-1]
            labels = labels[:, :true_length, :true_length]
        elif self.task_type == "residual_classification":
            true_length = attention_mask.shape[-1]
            labels = labels[:, :true_length]
        if self.pretrain_model_name == 'prostt5':
            attention_mask = attention_mask[::2]
        return embedding, labels, attention_mask
