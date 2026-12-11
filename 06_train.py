import gc
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

gc.collect()
torch.cuda.empty_cache()

# Class-Balanced Focal Loss (HAM10000 এর Class Imbalance সমাধানের জন্য)
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', weight=self.alpha)
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()

BATCH_SIZE = 16
LEARNING_RATE = 1e-4
EPOCHS = 40  # CosineAnnealingLR থাকায় ৪০ ইপকেই সেরা রেজাল্ট দেবে (প্রায় ১.৫-২ ঘণ্টায় শেষ হবে)

sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

fold_accuracies, fold_precisions, fold_sensitivities, fold_specificities = [], [], [], []
scaler = torch.amp.GradScaler('cuda')

for fold, (train_idx, val_idx) in enumerate(sgkf.split(df, df['label'], groups=df['lesion_id'])):
    print(f"\n========== PROPOSED MODEL (EfficientNet-B3 + Gated Fusion): FOLD {fold+1} / 5 ==========")
    
    train_df = df.iloc[train_idx]
    val_df = df.iloc[val_idx]
    
    # ক্লাস ওয়েট গণনা (মাইনরিটি ক্লাসকে গুরুত্ব দেওয়ার জন্য)
    class_weights = compute_class_weight('balanced', classes=np.unique(train_df['label']), y=train_df['label'])
    class_weights = torch.tensor(class_weights, dtype=torch.float).to(device)
    class_weights = torch.sqrt(class_weights)  # স্মুথ ওয়েট ব্যালেন্সিং
    
    train_ds = HAMMultimodalDataset(train_df, tabular_features[train_idx], transform=train_transform)
    val_ds = HAMMultimodalDataset(val_df, tabular_features[val_idx], transform=val_transform)
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True, drop_last=True, persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True)
    
    model = ProposedMultimodalSkinNet(tab_dim=tabular_features.shape[1], num_classes=7).to(device)
    
    criterion = FocalLoss(alpha=class_weights, gamma=1.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
    
    best_val_acc = 0.0
    best_metrics = None
    
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        
        for imgs, tabs, labels in train_loader:
            imgs, tabs, labels = imgs.to(device), tabs.to(device), labels.to(device)
            optimizer.zero_grad()
            
            with torch.amp.autocast('cuda'):
                outputs = model(imgs, tabs)
                loss = criterion(outputs, labels)
                
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item()
            
        scheduler.step()
        
        # প্রতি ইপকে ভ্যালিডেশন চেক করে সেরা মডেলটি সংরক্ষণ করা
        model.eval()
        all_preds, all_targets = [], []
        with torch.no_grad():
            for imgs, tabs, labels in val_loader:
                imgs, tabs = imgs.to(device), tabs.to(device)
                with torch.amp.autocast('cuda'):
                    outputs = model(imgs, tabs)
                preds = torch.argmax(outputs, dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_targets.extend(labels.numpy())
                
        acc = accuracy_score(all_targets, all_preds) * 100
        if acc > best_val_acc:
            best_val_acc = acc
            prec = precision_score(all_targets, all_preds, average='macro', zero_division=0) * 100
            sens = recall_score(all_targets, all_preds, average='macro', zero_division=0) * 100
            cm = confusion_matrix(all_targets, all_preds)
            FP = cm.sum(axis=0) - np.diag(cm)
            TN = cm.sum() - (FP + (cm.sum(axis=1) - np.diag(cm)) + np.diag(cm))
            spec = np.mean(TN / (TN + FP + 1e-7)) * 100
            best_metrics = (acc, prec, sens, spec)
            torch.save(model.state_dict(), f"proposed_effb3_fold{fold+1}.pth")
            
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch [{epoch+1}/{EPOCHS}] - Loss: {train_loss/len(train_loader):.4f} | Best Val Acc: {best_val_acc:.2f}%")
            
    acc, prec, sens, spec = best_metrics
    fold_accuracies.append(acc)
    fold_precisions.append(prec)
    fold_sensitivities.append(sens)
    fold_specificities.append(spec)
    
    res_str = f"Fold {fold+1} Best -> Acc: {acc:.2f}%, Prec: {prec:.2f}%, Sens: {sens:.2f}%, Spec: {spec:.2f}%"
    print(res_str)
    with open("proposed_results.txt", "a") as f:
        f.write(res_str + "\n")
        
    del model, optimizer, train_loader, val_loader
    gc.collect()
    torch.cuda.empty_cache()

final_summary = (
    "\n======================================================\n"
    f"PROPOSED AVERAGE ACCURACY    : {np.mean(fold_accuracies):.2f}% (Baseline: ~84.00%)\n"
    f"PROPOSED AVERAGE PRECISION   : {np.mean(fold_precisions):.2f}%\n"
    f"PROPOSED AVERAGE SENSITIVITY : {np.mean(fold_sensitivities):.2f}%\n"
    f"PROPOSED AVERAGE SPECIFICITY : {np.mean(fold_specificities):.2f}%\n"
    "======================================================\n"
)
print(final_summary)
with open("proposed_results.txt", "a") as f:
    f.write(final_summary)
