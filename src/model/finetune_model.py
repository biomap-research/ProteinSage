import torch
import torch.nn as nn
from src.model.pretrain_model_interface import PretrainModelInterface

class UniModel(nn.Module):
    def __init__(
        self,
        pretrain_model_name: str,
        task_type: str,
        finetune_type: str,
        num_classes: int,
        peft_type: str = "lora",
        **kwargs
    ):
        super().__init__()
        self.pretrain_model_name = pretrain_model_name
        self.task_type = task_type
        self.finetune_type = finetune_type
        hid_dim = 480
        if pretrain_model_name == 'ProteinSage650':
            self.input_dim = 1280
        
        if pretrain_model_name == "ProteinSage150":
            self.input_dim = 640
        
        if pretrain_model_name == "ProteinSage77":
            self.input_dim = 480
    
        self.proj = nn.Sequential(
            nn.Linear(self.input_dim, hid_dim),
            # nn.LayerNorm(hid_dim)
        )
        self.layernorm = nn.LayerNorm(hid_dim)
        if finetune_type == 'adapter':
            self.adapter = TransformerAdapter(
                input_dim=hid_dim,              
                hidden_dim=hid_dim,          
                num_layers=6,               
                num_heads=20,                
            )
        elif finetune_type == 'peft': 
            self.pretrain_model_interface = PretrainModelInterface(
                pretrain_model_name,
                task_type=self.task_type
            )
            self.pretrain_model_interface.setup_peft(
                peft_type=peft_type,
                **kwargs
            )
            self.pretrain_model = self.pretrain_model_interface.pretrain_model.model
        
        if task_type in ['classification', 'residual_classification']:
            self.task_head = nn.Linear(hid_dim, num_classes)
            self.loss = nn.CrossEntropyLoss()
        
        if task_type in [
            "regression",
            "pair_regression"
        ]:
            self.task_head = nn.Sequential(nn.Linear(hid_dim, 1),
                                           nn.Flatten(start_dim=0, end_dim=1))
            self.loss = nn.MSELoss()
        
        
        if task_type == 'contact':
            self.task_head = ContactPredictionHead(hid_dim)
            self.loss = ContatcLoss()
        
        if task_type in [
            'binary_classification', 
            'pair_binary_classification',
            'multi_labels_classification',
            'rho_classification',
        ]:
            self.task_head = nn.Linear(hid_dim, num_classes)
            self.loss = nn.BCEWithLogitsLoss()
    
    def forward(self, batch):
        if self.finetune_type == 'adapter':
            labels = batch['label']
            attention_mask = batch['attention_mask']
            embeddings = batch['embedding']
            proj_output = self.proj(embeddings)
            proj_output = self.adapter(proj_output, mask=attention_mask)

        elif self.finetune_type == "peft":
            out = self.pretrain_model_interface(batch)
            embeddings, labels, attention_mask = out
            proj_output = self.proj(embeddings.to(self.proj[0].weight.dtype))
        proj_output = self.layernorm(proj_output)
            
        if self.task_type == 'contact': # residue-level
            logits = self.task_head(proj_output)
            loss = self.loss(logits, labels.float(), attention_mask)
            return {'loss': loss, 'logits': logits, 'label': labels, 'attention_mask': attention_mask}
        
        elif self.task_type == 'residual_classification': # resideu-level
            logits = self.task_head(proj_output)
            logits = logits[attention_mask]
            labels = labels[attention_mask]
            loss = self.loss(logits, labels.long())
            return {'loss': loss, 'logits': logits, 'label': labels, 'attention_mask': attention_mask}
        
        else: # sequence-level
            pooled_output = torch.mean(proj_output, dim=1)
            logits = self.task_head(pooled_output)
            if isinstance(self.loss, nn.BCEWithLogitsLoss):
                labels = labels.float()
                if labels.ndim == 1:
                    labels = labels.unsqueeze(1)
            elif isinstance(self.loss, nn.CrossEntropyLoss):
                # logits = logits.float()
                labels = labels.long()
            else:
                # MSELoss, L1Loss 
                labels = labels.to(logits.dtype)
            loss = self.loss(logits, labels)
            return {'loss': loss, 'logits': logits, 'label': labels, 'attention_mask': attention_mask}
        
# Transformer Adapter
class TransformerAdapter(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, num_heads):
        super(TransformerAdapter, self).__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=input_dim,        
            nhead=num_heads,          
            dim_feedforward=hidden_dim*4,  
            activation='gelu',
            batch_first=True         
        )
        
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )

    def forward(self, x, mask=None):
        """
        x:  (batch_size, seq_len, dim)
        mask:  (batch_size, seq_len)
        """
    
        output = self.transformer_encoder(x, src_key_padding_mask=~mask)
        
        return output

class ContactPredictionHead(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        hidden_size *= 2
        self.activation_func = nn.functional.relu 
        last_size = hidden_size
        self.layers = torch.nn.ModuleList()
        self.final_activation = torch.nn.Sigmoid()
        for sz in [128, 1]:
            this_layer = torch.nn.Linear(last_size, sz, bias=True)
            last_size = sz
            torch.nn.init.kaiming_uniform_(this_layer.weight, nonlinearity='relu')
            torch.nn.init.zeros_(this_layer.bias)
            self.layers.append(this_layer)


    def forward(self, embeddings, **kwargs):
        logits = torch.cat([(embeddings[:,:,None]+embeddings[:,None,:]), torch.max(embeddings[:,:,None], embeddings[:,None,:])], dim=-1)
        for i, layer in enumerate(self.layers):
            if i > 0:
                logits = self.activation_func(logits)
            logits = layer(logits)
        return logits


class ContatcLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, logits, labels, attn_masks):
        """
        logits: logits Tensor of shape (batch_size, L, L)
        labels: Tensor of shape (batch_size, L, L)
        attn_masks: Tensor of shape (batch_size, L)
        """
        logits = logits.squeeze(-1).float()
        batch_size, L, _ = logits.shape

        # Create pairwise mask from 1D attention mask
        pairwise_mask = (attn_masks.unsqueeze(2) * attn_masks.unsqueeze(1)).bool()

        # Exclude positions where |i - j| < 6
        idxs = torch.arange(L, device=logits.device)
        distance_mask = (idxs.unsqueeze(0) - idxs.unsqueeze(1)).abs() > 6

        # Only consider upper triangle
        upper_triangle_mask = torch.triu(torch.ones((L, L), dtype=torch.bool, device=logits.device), diagonal=1)

        # Combine masks
        final_mask = pairwise_mask & distance_mask.unsqueeze(0) & upper_triangle_mask.unsqueeze(0)

        # Mask out invalid positions
        logits = logits[final_mask]
        labels = labels[final_mask]

        # Flatten and compute BCEWithLogits loss
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels.float())
        return loss
    

def top_L_div_5_precision(preds, labels, attn_masks):
    """
    preds: logits Tensor of shape (batch_size, L, L)
    labels: Tensor of shape (batch_size, L, L)
    attn_masks: Tensor of shape (batch_size, L)
    """
    batch_size, L, _ = preds.shape
    precisions = []

    # Precompute static masks
    idxs = torch.arange(L, device=preds.device)
    distance_mask = (idxs.unsqueeze(0) - idxs.unsqueeze(1)).abs() >= 6
    upper_triangle_mask = torch.triu(torch.ones((L, L), dtype=torch.bool, device=preds.device), diagonal=1)
    combined_static_mask = distance_mask & upper_triangle_mask

    for b in range(batch_size):
        pred = preds[b]  # (L, L)
        label = labels[b]  # (L, L)
        mask = attn_masks[b]  # (L,)

        # Only consider valid positions
        valid_mask = (mask.unsqueeze(0) * mask.unsqueeze(1)).bool()

        combined_mask = valid_mask & combined_static_mask

        pred_scores = pred[combined_mask].flatten()
        true_labels = label[combined_mask].flatten()
        if pred_scores.numel() == 0:
            continue

        # Apply sigmoid to logits to get probabilities
        pred_probs = torch.sigmoid(pred_scores)

        # Top L/5 (use valid sequence length, not padded L)
        valid_len = int(mask.sum().item())
        num_top = max(1, valid_len // 5)
        if pred_probs.numel() < num_top:
            num_top = pred_probs.numel()
        if num_top == 0:
            continue
        topk = torch.topk(pred_probs, k=num_top)
        top_indices = topk.indices

        top_true = true_labels[top_indices]
        precision = top_true.sum().float() / num_top
        precisions.append(precision)

    if not precisions:
        return {'Top(L/5)': preds.new_tensor(0.0)}
    return {'Top(L/5)': torch.stack(precisions).mean()}

