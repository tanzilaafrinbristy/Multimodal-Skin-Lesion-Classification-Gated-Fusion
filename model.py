import timm
from pytorch_tabnet.tab_network import TabNetNoEmbeddings
from linformer import Linformer

class MultimodalSkinCancerNet(nn.Module):
    def __init__(self, tab_dim, num_classes=7):
        super(MultimodalSkinCancerNet, self).__init__()
        
        # ১. Visual Stream: EfficientNet-B3
        self.visual_backbone = timm.create_model('efficientnet_b3', pretrained=True, num_classes=0)
        visual_dim = self.visual_backbone.num_features # 1536
        
        # ২. Tabular Stream: TabNet (Device bug fixed)
        self.tabnet = TabNetNoEmbeddings(input_dim=tab_dim, output_dim=128)
        self.tabnet.encoder.group_attention_matrix = self.tabnet.encoder.group_attention_matrix.to(device)
        tabular_dim = 128
        
        # ৩. Feature Projection & Linformer Attention Fusion
        self.fusion_proj = nn.Linear(visual_dim + tabular_dim, 256)
        self.linformer_attn = Linformer(
            dim=256,
            seq_len=1,
            depth=1,
            heads=8,
            k=64
        )
        
        # ৪. Classification Head
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )
        
    def forward(self, img, tab):
        v_feat = self.visual_backbone(img)                  # [Batch, 1536]
        t_feat, _ = self.tabnet(tab)                        # [Batch, 128]
        
        combined = torch.cat([v_feat, t_feat], dim=1)       # [Batch, 1664]
        projected = self.fusion_proj(combined).unsqueeze(1) # [Batch, 1, 256]
        
        fused = self.linformer_attn(projected).squeeze(1)   # [Batch, 256]
        out = self.classifier(fused)
        return out
