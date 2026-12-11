!pip install -q pytorch-tabnet linformer timm
import os
import glob
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.model_selection import StratifiedGroupKFold
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms

# Random Seed ফিক্স করা
def seed_everything(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

seed_everything(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("Using Device:", device)

# ১. অটোমেটিক ডেটাসেট পাথ খুঁজে বের করা
found_csv = glob.glob('/kaggle/input/**/HAM10000_metadata.csv', recursive=True)
if not found_csv:
    raise FileNotFoundError("ডান পাশের Input প্যানেলে ডেটাসেটটি যুক্ত করা আছে কি না চেক করো!")

metadata_path = found_csv[0]
base_dir = os.path.dirname(metadata_path)
print("Dataset found at:", base_dir)

df = pd.read_csv(metadata_path)

# দুটি ফোল্ডার থেকে সব ছবির পাথ ম্যাপ করা
image_paths = {os.path.splitext(os.path.basename(x))[0]: x 
               for x in glob.glob(os.path.join(base_dir, '**', '*.jpg'), recursive=True)}
df['image_path'] = df['image_id'].map(image_paths)
print("Total Images Mapped:", df['image_path'].notnull().sum())

# ২. ট্যাবুলার ডেটা প্রি-প্রসেসিং (Age, Sex, Localization)
df['age'] = df['age'].fillna(df['age'].mean())
df['sex'] = df['sex'].fillna('unknown')
df['localization'] = df['localization'].fillna('unknown')

# One-hot encoding এবং Scaling
tabular_df = pd.get_dummies(df[['age', 'sex', 'localization']], drop_first=True)
scaler = MinMaxScaler()
tabular_features = scaler.fit_transform(tabular_df).astype(np.float32)

# টার্গেট লেবেল এনকোডিং (৭টি ক্লাস)
le = LabelEncoder()
df['label'] = le.fit_transform(df['dx'])
class_names = list(le.classes_)
print("Classes:", class_names)
print("Tabular Feature Dimension:", tabular_features.shape[1])
