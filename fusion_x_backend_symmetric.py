import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from transformers import CLIPProcessor, CLIPModel, BertTokenizer, BertModel
from PIL import Image
import numpy as np
from tqdm import tqdm
import json
import os
from pathlib import Path
import logging
import time
from typing import List, Dict
import warnings
warnings.filterwarnings('ignore')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('fusion_x_symmetric.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def get_device():
    """Detect and return the best available device"""
    if torch.cuda.is_available():
        device = 'cuda'
        logger.info(f"✓ Using CUDA GPU: {torch.cuda.get_device_name(0)}")
    elif torch.backends.mps.is_available():
        device = 'mps'
        logger.info("✓ Using Apple Silicon GPU (MPS)")
    else:
        device = 'cpu'
        logger.info("✓ Using CPU")
    return device


class CrossAttentionFusionLayer(nn.Module):
    """
    CROSS-ATTENTION FUSION LAYER (as per PPRS)
    ===========================================
    
    This layer creates a unified multimodal representation space using:
    - Cross-attention between image and text modalities
    - Multi-head attention for diverse interaction patterns
    - Proper regularization to prevent overfitting
    
    Architecture:
    1. Cross-attention: Image queries attend to Text keys/values
    2. Residual connections with proper dimension matching
    3. Layer normalization for stability
    4. Dropout for regularization
    5. Final projection to unified space
    """
    
    def __init__(self, 
                 image_dim=512,      # CLIP image embedding dimension
                 text_dim=768,       # BERT text embedding dimension
                 hidden_dim=512,     # Hidden dimension for processing
                 output_dim=256,     # Unified representation dimension
                 num_heads=8,        # Multi-head attention heads
                 dropout=0.2):       # Increased dropout for regularization
        super(CrossAttentionFusionLayer, self).__init__()
        
        self.image_dim = image_dim
        self.text_dim = text_dim
        self.output_dim = output_dim
        
        # Input projection layers to match dimensions
        self.image_proj = nn.Linear(image_dim, hidden_dim)
        self.text_proj = nn.Linear(text_dim, hidden_dim)
        
        # Cross-attention: Image as query, Text as key/value
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Normalization layers
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        
        # Feed-forward network with regularization
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Dropout(dropout)
        )
        
        # Final projection to unified space
        self.output_projection = nn.Sequential(
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.Dropout(dropout * 0.5)  # Lower dropout for final layer
        )
        
        # Initialize weights properly
        self._init_weights()
        
        logger.info(f"✓ CrossAttentionFusionLayer: Image({image_dim}) + Text({text_dim}) → Unified({output_dim})")
        logger.info(f"  - Hidden dim: {hidden_dim}, Heads: {num_heads}, Dropout: {dropout}")
    
    def _init_weights(self):
        """Initialize weights with Xavier uniform"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, embed, modality='image', context_embed=None):
        """
        Forward pass with cross-attention
        
        Args:
            embed: Input embedding [batch, dim]
            modality: 'image' or 'text'
            context_embed: Context from other modality for cross-attention [batch, dim]
                          If None, uses self (for inference without other modality)
        
        Returns:
            Unified representation [batch, output_dim]
        """
        batch_size = embed.shape[0]
        
        # Project to hidden dimension
        if modality == 'image':
            x = self.image_proj(embed)  # [batch, hidden_dim]
        else:  # text
            x = self.text_proj(embed)   # [batch, hidden_dim]
        
        # Add sequence dimension for attention
        x = x.unsqueeze(1)  # [batch, 1, hidden_dim]
        
        # Cross-attention
        if context_embed is not None:
            # Project context to hidden dimension
            if modality == 'image':
                context = self.text_proj(context_embed)
            else:
                context = self.image_proj(context_embed)
            context = context.unsqueeze(1)  # [batch, 1, hidden_dim]
            
            # Cross-attention: x as query, context as key and value
            attended, _ = self.cross_attention(x, context, context)
        else:
            # Self-attention when no context (inference mode)
            attended, _ = self.cross_attention(x, x, x)
        
        # Residual connection + normalization
        x = self.norm1(x + attended)
        
        # Feed-forward network with residual
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)
        
        # Remove sequence dimension
        x = x.squeeze(1)  # [batch, hidden_dim]
        
        # Project to unified space
        output = self.output_projection(x)  # [batch, output_dim]
        
        # L2 normalize for better similarity computation
        output = nn.functional.normalize(output, p=2, dim=1)
        
        return output


class MultimodalDataset(Dataset):
    """Dataset for loading image-text pairs"""
    
    def __init__(self, data_path, clip_processor, bert_tokenizer, max_samples=None):
        self.data_path = Path(data_path)
        self.clip_processor = clip_processor
        self.bert_tokenizer = bert_tokenizer
        
        captions_file = self.data_path / "captions.json"
        with open(captions_file, 'r') as f:
            self.data = json.load(f)
        
        if max_samples:
            self.data = self.data[:max_samples]
        
        logger.info(f"✓ Loaded {len(self.data)} samples")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        img_path = self.data_path / "images" / "train2017" / item['image_file']
        
        try:
            image = Image.open(img_path).convert('RGB')
        except:
            # Fallback to blank image if file not found
            image = Image.new('RGB', (224, 224), color='white')
        
        return {
            'image': image,
            'caption': item['caption'],
            'image_id': item.get('image_id', idx)
        }


class EvaluationMetrics:
    """Metrics for evaluating multimodal representation quality"""
    
    @staticmethod
    def recall_at_k(similarities, k_values=[1, 5, 10]):
        """Calculate Recall@K for retrieval tasks"""
        batch_size = similarities.shape[0]
        recalls = {}
        sorted_indices = torch.argsort(similarities, dim=1, descending=True)
        
        for k in k_values:
            correct = 0
            for i in range(batch_size):
                if i in sorted_indices[i, :k]:
                    correct += 1
            recalls[f'R@{k}'] = correct / batch_size
        
        return recalls
    
    @staticmethod
    def modality_gap(image_embeds, text_embeds):
        """
        Calculate modality gap (lower is better alignment)
        
        Gap = mean distance between matched image-text pairs
        """
        assert image_embeds.shape[0] == text_embeds.shape[0], "Batch sizes must match"
        
        # Compute pairwise distances for matched pairs
        distances = torch.norm(image_embeds - text_embeds, dim=1)
        gap = distances.mean().item()
        
        return gap


class FusionXSystem:
    """
    Main system combining CLIP (image), BERT (text), and fusion layer
    """
    def __init__(self, device=None, use_cached_models=True):
        self.device = device if device else get_device()
        
        logger.info("\n" + "="*70)
        logger.info("Initializing FUSION-X System Components")
        logger.info("="*70)
        
        # Load CLIP for image encoding
        logger.info("1️⃣  Loading CLIP (Image Encoder)...")
        clip_model_name = "openai/clip-vit-base-patch32"
        self.clip_processor = CLIPProcessor.from_pretrained(clip_model_name)
        self.clip_model = CLIPModel.from_pretrained(clip_model_name).to(self.device)
        self.clip_model.eval()
        for param in self.clip_model.parameters():
            param.requires_grad = False
        logger.info(f"   ✓ CLIP loaded: {clip_model_name}")
        
        # Load BERT for text encoding (as per PPRS specification)
        logger.info("2️⃣  Loading BERT (Text Encoder)...")
        bert_model_name = "bert-base-uncased"
        self.bert_tokenizer = BertTokenizer.from_pretrained(bert_model_name)
        self.bert_model = BertModel.from_pretrained(bert_model_name).to(self.device)
        self.bert_model.eval()
        for param in self.bert_model.parameters():
            param.requires_grad = False
        logger.info(f"   ✓ BERT loaded: {bert_model_name}")
        
        # Initialize fusion layer (learnable component)
        logger.info("3️⃣  Initializing Fusion Layer...")
        self.fusion_layer = CrossAttentionFusionLayer(
            image_dim=512,   # CLIP output
            text_dim=768,    # BERT output
            hidden_dim=512,
            output_dim=256,  # Unified space
            num_heads=8,
            dropout=0.2
        ).to(self.device)
        
        logger.info("="*70)
        logger.info("✓ System Ready")
        logger.info("="*70 + "\n")
    
    def encode_image(self, images: List[Image.Image]) -> torch.Tensor:
        """Encode images using CLIP"""
        inputs = self.clip_processor(images=images, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.clip_model.get_image_features(**inputs)
        
        return outputs
    
    def encode_text(self, texts: List[str]) -> torch.Tensor:
        """Encode texts using BERT"""
        inputs = self.bert_tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=77,
            return_tensors="pt"
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.bert_model(**inputs)
            # Use [CLS] token embedding
            embeddings = outputs.last_hidden_state[:, 0, :]
        
        return embeddings
    
    def train_fusion_layer(self, train_loader, val_loader, epochs=20, lr=5e-4, weight_decay=1e-4):
        """Train the fusion layer with proper regularization"""
        
        self.fusion_layer.train()
        optimizer = optim.AdamW(
            self.fusion_layer.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )
        
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=2
        )
        
        history = {'train_loss': [], 'val_loss': [], 'val_r1': []}
        best_val_loss = float('inf')
        patience_counter = 0
        max_patience = 5
        
        for epoch in range(epochs):
            # Training phase
            self.fusion_layer.train()
            train_losses = []
            
            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
            for batch in pbar:
                images = batch['image']
                captions = batch['caption']
                
                # Get frozen embeddings
                img_embeds = self.encode_image(images)
                txt_embeds = self.encode_text(captions)
                
                # Forward through fusion layer WITH cross-attention
                img_fused = self.fusion_layer(img_embeds, modality='image', context_embed=txt_embeds)
                txt_fused = self.fusion_layer(txt_embeds, modality='text', context_embed=img_embeds)
                
                # Contrastive loss
                similarity = torch.matmul(img_fused, txt_fused.T) / 0.07
                labels = torch.arange(len(img_fused)).to(self.device)
                
                loss_i2t = nn.functional.cross_entropy(similarity, labels)
                loss_t2i = nn.functional.cross_entropy(similarity.T, labels)
                loss = (loss_i2t + loss_t2i) / 2
                
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.fusion_layer.parameters(), max_norm=1.0)
                optimizer.step()
                
                train_losses.append(loss.item())
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})
            
            avg_train_loss = np.mean(train_losses)
            
            # Validation phase
            self.fusion_layer.eval()
            val_losses = []
            all_img_fused = []
            all_txt_fused = []
            
            with torch.no_grad():
                for batch in val_loader:
                    images = batch['image']
                    captions = batch['caption']
                    
                    img_embeds = self.encode_image(images)
                    txt_embeds = self.encode_text(captions)
                    
                    img_fused = self.fusion_layer(img_embeds, modality='image', context_embed=txt_embeds)
                    txt_fused = self.fusion_layer(txt_embeds, modality='text', context_embed=img_embeds)
                    
                    similarity = torch.matmul(img_fused, txt_fused.T) / 0.07
                    labels = torch.arange(len(img_fused)).to(self.device)
                    
                    loss_i2t = nn.functional.cross_entropy(similarity, labels)
                    loss_t2i = nn.functional.cross_entropy(similarity.T, labels)
                    loss = (loss_i2t + loss_t2i) / 2
                    
                    val_losses.append(loss.item())
                    all_img_fused.append(img_fused)
                    all_txt_fused.append(txt_fused)
            
            avg_val_loss = np.mean(val_losses)
            
            # Calculate R@1
            all_img_fused = torch.cat(all_img_fused, dim=0)
            all_txt_fused = torch.cat(all_txt_fused, dim=0)
            similarity_matrix = torch.matmul(all_img_fused, all_txt_fused.T)
            
            metrics = EvaluationMetrics()
            recalls = metrics.recall_at_k(similarity_matrix, k_values=[1])
            val_r1 = recalls['R@1']
            
            history['train_loss'].append(avg_train_loss)
            history['val_loss'].append(avg_val_loss)
            history['val_r1'].append(val_r1)
            
            logger.info(f"Epoch {epoch+1}/{epochs} - "
                       f"Train Loss: {avg_train_loss:.4f}, "
                       f"Val Loss: {avg_val_loss:.4f}, "
                       f"Val R@1: {val_r1:.2%}")
            
            scheduler.step(avg_val_loss)
            
            # Early stopping
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                patience_counter = 0
                self.save_model('models/fusion_layer_symmetric_best.pt')
                logger.info(f"  → Best model saved (val_loss: {best_val_loss:.4f})")
            else:
                patience_counter += 1
                if patience_counter >= max_patience:
                    logger.info(f"Early stopping triggered after {epoch+1} epochs")
                    break
        
        return history
    
    def save_model(self, path):
        """Save fusion layer weights"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            'fusion_layer': self.fusion_layer.state_dict(),
            'config': {
                'image_dim': 512,
                'text_dim': 768,
                'output_dim': 256,
                'num_heads': 8,
                'dropout': 0.2
            }
        }, path)
        logger.info(f"✓ Saved model to {path}")
    
    def load_model(self, path):
        """Load fusion layer weights"""
        checkpoint = torch.load(path, map_location=self.device)
        self.fusion_layer.load_state_dict(checkpoint['fusion_layer'])
        self.fusion_layer.eval()
        logger.info(f"✓ Loaded model from {path}")


# ============================================================================
# MULTI-AGENT COORDINATION: SYMMETRIC REFERENTIAL GAME
# ============================================================================

class BaselineAgentT:
    """
    SYMMETRIC Baseline agent (transmitter) WITH visual context
    
    Now has equal access to visual information as FusionAgentT
    Uses simple concatenation instead of cross-attention
    """
    def __init__(self, fusion_system):
        self.fusion_system = fusion_system
        # Simple projection layer for baseline (concatenate and project)
        self.simple_fusion = nn.Sequential(
            nn.Linear(768 + 512, 512),  # text_dim + image_dim -> hidden
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256),  # hidden -> output_dim (same as fusion)
            nn.LayerNorm(256)
        ).to(fusion_system.device)
    
    def process_and_send(self, caption: str, candidate_images: List[Image.Image]) -> torch.Tensor:
        """
        SYMMETRIC: Now uses visual context (same as FusionAgentT)
        
        Args:
            caption: Text description
            candidate_images: All candidate images (target + distractors)
                             NOW USED for fair comparison
        
        Returns:
            Fused message vector (256D) using simple concatenation
        """
        # Encode text
        txt_embed = self.fusion_system.encode_text([caption])  # [1, 768]
        
        # Encode all candidate images and create context
        img_embeds = self.fusion_system.encode_image(candidate_images)  # [N, 512]
        
        # Use mean pooling to create a single image context vector
        img_context = img_embeds.mean(dim=0, keepdim=True)  # [1, 512]
        
        # Simple concatenation fusion (baseline approach)
        combined = torch.cat([txt_embed, img_context], dim=1)  # [1, 1280]
        
        # Project to unified space
        message = self.simple_fusion(combined)  # [1, 256]
        
        # L2 normalize
        message = nn.functional.normalize(message, p=2, dim=1)
        
        return message


class BaselineAgentV:
    """
    SYMMETRIC Baseline agent (receiver)
    
    Uses same protocol as FusionAgentV
    """
    def __init__(self, fusion_system):
        self.fusion_system = fusion_system
        # Simple projection for images
        self.image_proj = nn.Sequential(
            nn.Linear(512, 256),
            nn.LayerNorm(256)
        ).to(fusion_system.device)
    
    def select_image(self, images: List[Image.Image], message_vector: torch.Tensor, 
                    original_caption: str = None) -> int:
        """
        SYMMETRIC: Select image using same protocol as FusionAgentV
        
        Args:
            images: Candidate images
            message_vector: Message from Agent T (256D)
            original_caption: Not used (fair protocol)
        
        Returns:
            Index of selected image
        """
        # Encode all images
        img_embeds = self.fusion_system.encode_image(images)  # [N, 512]
        
        # Project to same space as message
        img_proj = self.image_proj(img_embeds)  # [N, 256]
        img_proj = nn.functional.normalize(img_proj, p=2, dim=1)
        
        # Compute similarities with message
        similarities = torch.matmul(img_proj, message_vector.T).squeeze()  # [N]
        
        return torch.argmax(similarities).item()


class FusionAgentT:
    """
    FUSION-X agent (transmitter) with cross-attention
    
    Now evaluated fairly against baseline with equal visual context
    """
    def __init__(self, fusion_system):
        self.fusion_system = fusion_system
    
    def process_and_send(self, caption: str, candidate_images: List[Image.Image]) -> torch.Tensor:
        """
        Send fused representation using cross-attention
        
        Args:
            caption: Text description
            candidate_images: All candidate images (target + distractors)
                             Provides visual context for better message encoding
        
        Returns:
            Fused message vector (256D) with cross-modal understanding
        """
        # Encode text
        txt_embed = self.fusion_system.encode_text([caption])  # [1, 768]
        
        # Encode all candidate images and create context
        img_embeds = self.fusion_system.encode_image(candidate_images)  # [N, 512]
        
        # Use mean pooling to create a single image context vector
        img_context = img_embeds.mean(dim=0, keepdim=True)  # [1, 512]
        
        # Cross-attention fusion: Text with Image context
        txt_fused = self.fusion_system.fusion_layer(
            txt_embed, 
            modality='text', 
            context_embed=img_context  # ✅ Image context provided
        )
        
        return txt_fused


class FusionAgentV:
    """
    FUSION-X agent (receiver)
    
    Protocol remains the same - no caption context
    """
    def __init__(self, fusion_system):
        self.fusion_system = fusion_system
    
    def select_image(self, images: List[Image.Image], message_vector: torch.Tensor, 
                    original_caption: str = None) -> int:
        """
        Select image by comparing fused representations with message
        
        SYMMETRIC PROTOCOL:
        - Both baseline and fusion agents now have equal information access
        - Agent V does not see caption (fair for both)
        
        Args:
            images: Candidate images to choose from
            message_vector: Message from Agent T (256D)
            original_caption: Not used (fair protocol)
        
        Returns:
            Index of selected image
        """
        # Encode all images
        img_embeds = self.fusion_system.encode_image(images)  # [N, 512]
        
        # Fuse images WITHOUT text context
        img_fused = self.fusion_system.fusion_layer(
            img_embeds, 
            modality='image', 
            context_embed=None  # No caption context (symmetric with baseline)
        )  # [N, 256]
        
        # Compute similarities with message
        similarities = torch.matmul(img_fused, message_vector.T).squeeze()  # [N]
        
        return torch.argmax(similarities).item()


class ReferentialGame:
    """
    SYMMETRIC Referential Game for Fair Multi-Agent Coordination Evaluation
    
    Both baseline and fusion agents now have:
    - Equal access to visual context (Agent T sees all images)
    - No caption access for Agent V
    - Fair comparison of fusion quality vs. simple concatenation
    """
    def __init__(self, fusion_system, use_fusion: bool, num_distractors=9):
        self.fusion_system = fusion_system
        self.num_distractors = num_distractors
        self.use_fusion = use_fusion
        
        if use_fusion:
            self.agent_t = FusionAgentT(fusion_system)
            self.agent_v = FusionAgentV(fusion_system)
            logger.info("✓ Initialized FUSION-X agents (cross-attention)")
        else:
            self.agent_t = BaselineAgentT(fusion_system)
            self.agent_v = BaselineAgentV(fusion_system)
            logger.info("✓ Initialized BASELINE agents (simple concatenation)")
    
    def run_trial(self, target_image, target_caption, distractor_images):
        """
        Run a single trial of the SYMMETRIC referential game
        
        SYMMETRIC PROTOCOL:
        - Agent T: Encodes message WITH visual context (both baseline and fusion)
        - Agent V: Selects image WITHOUT caption context (both baseline and fusion)
        
        This ensures fair comparison of fusion methods with equal information access.
        """
        start_time = time.time()
        
        # Prepare all images (target + distractors)
        all_images = [target_image] + distractor_images
        
        # Shuffle images to prevent position bias
        import random
        indices = list(range(len(all_images)))
        random.shuffle(indices)
        shuffled_images = [all_images[i] for i in indices]
        correct_position = indices.index(0)
        
        # Agent T sends message WITH visual context (both baseline and fusion)
        message_vector = self.agent_t.process_and_send(
            target_caption, 
            shuffled_images  # ✅ Both agents get visual context now
        )
        
        # Agent V selects image WITHOUT caption (both baseline and fusion)
        selected_idx = self.agent_v.select_image(shuffled_images, message_vector)
        
        latency = time.time() - start_time
        
        return {
            'correct': selected_idx == correct_position,
            'latency': latency,
            'selected_idx': selected_idx,
            'correct_idx': correct_position
        }
    
    def evaluate(self, test_data, num_trials=100):
        """Evaluate over multiple trials"""
        results = {'correct': 0, 'total': 0, 'latencies': []}
        
        self.fusion_system.fusion_layer.eval()
        
        import random
        desc = 'FUSION-X' if self.use_fusion else 'BASELINE'
        for _ in tqdm(range(num_trials), desc=f"{desc} (Symmetric)"):
            target = random.choice(test_data)
            distractors = random.sample(
                [d for d in test_data if d != target],
                self.num_distractors
            )
            
            trial_result = self.run_trial(
                target['image'],
                target['caption'],
                [d['image'] for d in distractors]
            )
            
            results['total'] += 1
            if trial_result['correct']:
                results['correct'] += 1
            results['latencies'].append(trial_result['latency'])
        
        results['accuracy'] = results['correct'] / results['total']
        results['avg_latency'] = np.mean(results['latencies'])
        
        logger.info(f"{desc} (Symmetric) - Accuracy: {results['accuracy']:.2%}, "
                   f"Latency: {results['avg_latency']*1000:.2f}ms")
        
        return results


def collate_fn(batch):
    """Custom collate function for DataLoader"""
    return {
        'image': [item['image'] for item in batch],
        'caption': [item['caption'] for item in batch],
        'image_id': [item['image_id'] for item in batch]
    }


# ============================================================================
# MAIN TRAINING SCRIPT
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("FUSION-X SYMMETRIC IMPLEMENTATION")
    print("="*70)
    print("Changes from asymmetric version:")
    print("  ✓ Baseline agents NOW have visual context access")
    print("  ✓ Fair comparison: cross-attention vs. simple concatenation")
    print("  ✓ Both agents process information equally")
    print("  ✓ Tests pure fusion quality, not information advantage")
    print("="*70 + "\n")
    
    CONFIG = {
        'data_path': 'data/coco',
        'batch_size': 32,
        'epochs': 10,
        'learning_rate': 5e-4,
        'weight_decay': 1e-4,
        'max_samples': 1000
    }
    
    # Initialize system
    logger.info("Initializing FUSION-X System...")
    system = FusionXSystem(use_cached_models=True)
    
    # Load dataset
    logger.info(f"\nLoading dataset from {CONFIG['data_path']}...")
    dataset = MultimodalDataset(
        CONFIG['data_path'],
        system.clip_processor,
        system.bert_tokenizer,
        max_samples=CONFIG['max_samples']
    )
    
    # Split dataset
    train_size = int(0.7 * len(dataset))
    val_size = int(0.15 * len(dataset))
    test_size = len(dataset) - train_size - val_size
    
    train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
        dataset,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=CONFIG['batch_size'],
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=CONFIG['batch_size'],
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn
    )
    
    logger.info(f"Dataset split: Train={len(train_dataset)}, "
               f"Val={len(val_dataset)}, Test={len(test_dataset)}")
    
    # Train fusion layer
    logger.info("\n" + "="*70)
    logger.info("STARTING TRAINING")
    logger.info("="*70 + "\n")
    
    history = system.train_fusion_layer(
        train_loader,
        val_loader,
        epochs=CONFIG['epochs'],
        lr=CONFIG['learning_rate'],
        weight_decay=CONFIG['weight_decay']
    )
    
    # Save final model and history
    system.save_model('models/fusion_layer_symmetric_final.pt')
    
    os.makedirs('results', exist_ok=True)
    with open('results/training_history_symmetric.json', 'w') as f:
        json.dump(history, f, indent=2)
    
    logger.info("\n" + "="*70)
    logger.info("✓ TRAINING COMPLETE!")
    logger.info("="*70)
    logger.info(f"Saved: models/fusion_layer_symmetric_final.pt")
    logger.info(f"Saved: results/training_history_symmetric.json")
    logger.info("\nNext: Run evaluation script (compare_backend_symmetric.py)")
    logger.info("="*70 + "\n")