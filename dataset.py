class HAMMultimodalDataset(Dataset):
    def __init__(self, df, tab_data, transform=None):
        self.df = df.reset_index(drop=True)
        self.tab_data = tab_data
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_path = self.df.loc[idx, 'image_path']
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
            
        tab = torch.tensor(self.tab_data[idx], dtype=torch.float32)
        label = torch.tensor(self.df.loc[idx, 'label'], dtype=torch.long)
        
        return image, tab, label

# পেপার অনুযায়ী ৩০০x৩০০ সাইজ ও ডেটা অগমেন্টেশন
train_transform = transforms.Compose([
    transforms.Resize((300, 300)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(20),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((300, 300)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])
