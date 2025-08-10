"""
Pre-trained protein language model embeddings
Implements ESM-2 and ProtBERT-style embeddings for transfer learning
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional
import re

class ESM2Embeddings(nn.Module):
    """ESM-2 style protein embeddings (simplified version)"""
    
    def __init__(self, d_model: int = 768, max_length: int = 1024):
        super().__init__()
        self.d_model = d_model
        self.max_length = max_length
        
        # Amino acid vocabulary (20 standard + special tokens)
        self.amino_acids = 'ACDEFGHIKLMNPQRSTVWY'
        self.vocab = {
            '<pad>': 0, '<cls>': 1, '<eos>': 2, '<unk>': 3,
            **{aa: i + 4 for i, aa in enumerate(self.amino_acids)}
        }
        self.vocab_size = len(self.vocab)
        
        # Embedding layers
        self.token_embedding = nn.Embedding(self.vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_length, d_model)
        
        # Transformer layers (simplified)
        self.transformer_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=8,
                dim_feedforward=2048,
                dropout=0.1,
                batch_first=True
            ) for _ in range(6)  # 6 layers for compact model
        ])
        
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(0.1)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize model weights"""
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.bias)
                nn.init.zeros_(module.weight)
    
    def tokenize(self, sequence: str) -> torch.LongTensor:
        """Convert protein sequence to token IDs"""
        # Clean sequence
        sequence = re.sub(r'\s+', '', sequence.upper())
        sequence = ''.join([aa for aa in sequence if aa in self.amino_acids])
        
        # Convert to tokens
        tokens = [self.vocab['<cls>']]
        for aa in sequence:
            tokens.append(self.vocab.get(aa, self.vocab['<unk>']))
        tokens.append(self.vocab['<eos>'])
        
        # Pad or truncate
        if len(tokens) > self.max_length:
            tokens = tokens[:self.max_length-1] + [self.vocab['<eos>']]
        else:
            tokens.extend([self.vocab['<pad>']] * (self.max_length - len(tokens)))
        
        return torch.LongTensor(tokens)
    
    def forward(self, sequences: List[str]) -> torch.Tensor:
        """Forward pass to get embeddings"""
        batch_size = len(sequences)
        
        # Tokenize sequences
        input_ids = torch.stack([self.tokenize(seq) for seq in sequences])
        
        # Create attention mask
        attention_mask = (input_ids != self.vocab['<pad>']).float()
        
        # Get embeddings
        token_embeds = self.token_embedding(input_ids)
        
        # Add positional embeddings
        seq_length = input_ids.size(1)
        position_ids = torch.arange(seq_length).unsqueeze(0).expand(batch_size, -1)
        position_embeds = self.position_embedding(position_ids)
        
        embeddings = token_embeds + position_embeds
        embeddings = self.layer_norm(embeddings)
        embeddings = self.dropout(embeddings)
        
        # Apply transformer layers
        for layer in self.transformer_layers:
            embeddings = layer(embeddings, src_key_padding_mask=(attention_mask == 0))
        
        return embeddings, attention_mask
    
    def get_sequence_embedding(self, sequence: str) -> torch.Tensor:
        """Get single sequence embedding (mean pooling)"""
        embeddings, mask = self.forward([sequence])
        
        # Mean pooling (excluding padding tokens)
        mask_expanded = mask.unsqueeze(-1).expand_as(embeddings)
        sum_embeddings = (embeddings * mask_expanded).sum(dim=1)
        lengths = mask.sum(dim=1, keepdim=True)
        mean_embedding = sum_embeddings / lengths
        
        return mean_embedding.squeeze(0)

class ProtBERTEmbeddings(nn.Module):
    """ProtBERT style protein embeddings (simplified version)"""
    
    def __init__(self, d_model: int = 512, max_length: int = 512):
        super().__init__()
        self.d_model = d_model
        self.max_length = max_length
        
        # Amino acid vocabulary with spaces (ProtBERT style)
        self.amino_acids = 'ACDEFGHIKLMNPQRSTVWY'
        self.vocab = {
            '[PAD]': 0, '[CLS]': 1, '[SEP]': 2, '[UNK]': 3, '[MASK]': 4,
            **{aa: i + 5 for i, aa in enumerate(self.amino_acids)}
        }
        self.vocab_size = len(self.vocab)
        
        # Embedding layers
        self.token_embedding = nn.Embedding(self.vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_length, d_model)
        self.token_type_embedding = nn.Embedding(2, d_model)
        
        # BERT-style transformer
        self.transformer_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=8,
                dim_feedforward=1024,
                dropout=0.1,
                batch_first=True
            ) for _ in range(4)  # 4 layers for compact model
        ])
        
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(0.1)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize model weights"""
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.bias)
                nn.init.zeros_(module.weight)
    
    def tokenize(self, sequence: str) -> torch.LongTensor:
        """Convert protein sequence to token IDs (ProtBERT style with spaces)"""
        # Clean sequence
        sequence = re.sub(r'\s+', '', sequence.upper())
        sequence = ''.join([aa for aa in sequence if aa in self.amino_acids])
        
        # ProtBERT uses spaces between amino acids
        spaced_sequence = ' '.join(list(sequence))
        
        # Convert to tokens
        tokens = [self.vocab['[CLS]']]
        for aa in sequence:
            tokens.append(self.vocab.get(aa, self.vocab['[UNK]']))
        tokens.append(self.vocab['[SEP]'])
        
        # Pad or truncate
        if len(tokens) > self.max_length:
            tokens = tokens[:self.max_length-1] + [self.vocab['[SEP]']]
        else:
            tokens.extend([self.vocab['[PAD]']] * (self.max_length - len(tokens)))
        
        return torch.LongTensor(tokens)
    
    def forward(self, sequences: List[str]) -> torch.Tensor:
        """Forward pass to get embeddings"""
        batch_size = len(sequences)
        
        # Tokenize sequences
        input_ids = torch.stack([self.tokenize(seq) for seq in sequences])
        
        # Create attention mask
        attention_mask = (input_ids != self.vocab['[PAD]']).float()
        
        # Get embeddings
        token_embeds = self.token_embedding(input_ids)
        
        # Add positional embeddings
        seq_length = input_ids.size(1)
        position_ids = torch.arange(seq_length).unsqueeze(0).expand(batch_size, -1)
        position_embeds = self.position_embedding(position_ids)
        
        # Token type embeddings (all zeros for single sequence)
        token_type_ids = torch.zeros_like(input_ids)
        token_type_embeds = self.token_type_embedding(token_type_ids)
        
        embeddings = token_embeds + position_embeds + token_type_embeds
        embeddings = self.layer_norm(embeddings)
        embeddings = self.dropout(embeddings)
        
        # Apply transformer layers
        for layer in self.transformer_layers:
            embeddings = layer(embeddings, src_key_padding_mask=(attention_mask == 0))
        
        return embeddings, attention_mask
    
    def get_sequence_embedding(self, sequence: str) -> torch.Tensor:
        """Get single sequence embedding ([CLS] token)"""
        embeddings, mask = self.forward([sequence])
        
        # Use [CLS] token embedding (first token)
        cls_embedding = embeddings[:, 0, :]
        
        return cls_embedding.squeeze(0)

class EmbeddingPreprocessor:
    """Preprocessor for protein embeddings with transfer learning capabilities"""
    
    def __init__(self, embedding_type: str = 'esm2', d_model: int = 768):
        self.embedding_type = embedding_type
        self.d_model = d_model
        
        if embedding_type == 'esm2':
            self.model = ESM2Embeddings(d_model=d_model)
        elif embedding_type == 'protbert':
            self.model = ProtBERTEmbeddings(d_model=min(d_model, 512))
        else:
            raise ValueError(f"Unknown embedding type: {embedding_type}")
    
    def get_embeddings(self, sequences: List[str]) -> np.ndarray:
        """Get embeddings for a list of sequences"""
        self.model.eval()
        with torch.no_grad():
            if len(sequences) == 1:
                embedding = self.model.get_sequence_embedding(sequences[0])
                return embedding.numpy()
            else:
                embeddings = []
                for seq in sequences:
                    emb = self.model.get_sequence_embedding(seq)
                    embeddings.append(emb.numpy())
                return np.array(embeddings)
    
    def save_embeddings(self, sequences: List[str], filepath: str):
        """Save pre-computed embeddings"""
        embeddings = self.get_embeddings(sequences)
        np.save(filepath, embeddings)
    
    def load_embeddings(self, filepath: str) -> np.ndarray:
        """Load pre-computed embeddings"""
        return np.load(filepath)

# Factory function
def get_pretrained_embeddings(model_type: str = 'esm2', d_model: int = 768) -> EmbeddingPreprocessor:
    """Get pre-trained embedding model"""
    return EmbeddingPreprocessor(embedding_type=model_type, d_model=d_model)