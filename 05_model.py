import torch
import torch.nn as nn
import timm

class CrossModalGatedFusion(nn.Module):
    """ছবি এবং ক্লিনিক্যাল ফিচারের গুরুত্ব ডাইনামিকভাবে নিয়ন্ত্রণ করার জন্য Gated Attention"""
    def __init__(self, embed_dim=256):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=4, batch_first=True)
        self.gate = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, 2),
            nn.Softmax(dim=-1)
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, v_feat, t_feat):
        v_seq = v_feat.unsqueeze(1)  # (B, 1, D)
        t_seq = t_feat.unsqueeze(1)  # (B, 1, D)
        
        # Cross-attention: ইমেজ ও ক্লিনিক্যাল ডেটার পারস্পরিক সম্পর্ক
        attn_out, _ = self.cross_attn(query=v_seq, key=t_seq, value=t_seq)
        attn_out = attn_out.squeeze(1)
        
        # Adaptive Gating weights নির্ণয়
        weights = self.gate(torch.cat([v_feat, t_feat], dim=-1))  # (B, 2)
        w_v = weights[:, 0:1]
        w_t = weights[:, 1:2]
        
        fused = self.norm(w_v * v_feat + w_t * (t_feat + attn_out))
        return fused

class ProposedMultimodalSkinNet(nn.Module):
    def __init__(self, tab_dim, num_classes=7, embed_dim=256, modality_dropout_p=0.25):
        super().__init__()
        self.modality_dropout_p = modality_dropout_p
        
        # ১. মূল পেপারের ভিজ্যুয়াল এনকোডার: EfficientNet-B3 (অপরিবর্তিত রাখা হলো)
        self.visual_encoder = timm.create_model('efficientnet_b3', pretrained=True, num_classes=0)
        vis_in_features = self.visual_encoder.num_features  # 1536 features
        self.vis_proj = nn.Sequential(
            nn.Linear(vis_in_features, embed_dim),
            nn.BatchNorm1d(embed_dim),
            nn.GELU(),
            nn.Dropout(0.3)
        )
        
        # ২. ক্লিনিক্যাল ট্যাবুলার এনকোডার
        self.tab_net = nn.Sequential(
            nn.Linear(tab_dim, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, embed_dim),
            nn.BatchNorm1d(embed_dim),
            nn.GELU()
        )
        
        # ৩. প্রস্তাবিত Cross-Modal Gated Fusion
        self.fusion = CrossModalGatedFusion(embed_dim=embed_dim)
        
        # ৪. ক্লাসিফায়ার হেড
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, 128),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, img, tab):
        v_feat = self.vis_proj(self.visual_encoder(img))
        
        # ট্রেনিংয়ের সময় Modality Dropout (মিসিং ক্লিনিক্যাল ডেটার জন্য রোবাস্ট করতে)
        if self.training and self.modality_dropout_p > 0:
            mask = (torch.rand(tab.size(0), 1, device=tab.device) > self.modality_dropout_p).float()
            tab = tab * mask
            
        t_feat = self.tab_net(tab)
        fused_feat = self.fusion(v_feat, t_feat)
        return self.classifier(fused_feat)
