# Upload kaggle.json file (API key)

from google.colab import files
files.upload()

# Create Kaggle directory and move API key there

!mkdir -p ~/.kaggle
!mv kaggle.json ~/.kaggle/

# Set correct permissions for security

!chmod 600 ~/.kaggle/kaggle.json

!pip install kaggle

# Install Kaggle package

!kaggle datasets download -d a2015003713/militaryaircraftdetectiondataset

# Unzip dataset into a folder

!unzip militaryaircraftdetectiondataset.zip -d /content/dataset

# Check what files are inside dataset folder

import os

print(os.listdir("/content/dataset"))

# Path where actual dataset is stored

dataset_path = "/content/dataset/dataset"

# Check number of files and preview first 5

import os

print(len(os.listdir(dataset_path)))
print(os.listdir(dataset_path)[:5])

# Pick one sample image and check if its annotation CSV exists

sample = os.listdir(dataset_path)[0]
csv_file = sample.rsplit('.', 1)[0] + '.csv'

print("Image:", sample)
print("CSV exists:", os.path.exists(os.path.join(dataset_path, csv_file)))

# IMPORT REQUIRED LIBRARIES

import os
import random
import warnings

import cv2
cv2.setNumThreads(0)  # prevent CPU oversubscription in Colab

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import plotly.express as px

# Dask for parallel processing

import dask.bag as db
from dask.diagnostics import ProgressBar

# ML utilities

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Avoid unnecessary warnings

warnings.filterwarnings('ignore')

# CLASS LABELS (Aircraft Types)

class_names = ['A-10', 'A-400M', 'AG-600','AH-64', 'AV-8B', 'An-124',
               'An-22', 'An-225', 'An-72','B-1', 'B-2', 'B-21', 'B-52',
               'Be-200', 'C-1', 'C-130', 'C-17','C-2', 'C-390', 'C-5', 
               'CH-47', 'CH-53','CL-415', 'E-2', 'E-7', 'EF-2000', 'EMB-314',
               'F-117', 'F-14', 'F-15', 'F-16', 'F-22', 'F-35',
               'F-4', 'F/A-18', 'H-6', 'Il-76', 'J-10', 'J-20', 'J-35',
               'J-36', 'J-50', 'JAS-39', 'JF-17', 'JH-7', 'KAAN', 'KC-135',
               'KF-21', 'KJ-600', 'Ka-27', 'Ka-52', 'MQ-9', 'Mi-24', 'Mi-26',
               'Mi-28', 'Mi-8', 'Mig-29', 'Mig-31', 'Mirage2000', 'P-3', 'RQ-4',
               'Rafale', 'SR-71', 'Su-24', 'Su-25', 'Su-34', 'Su-57', 'TB-001', 'TB-2',
               'Tejas', 'Tornado', 'Tu-160', 'Tu-22M', 'Tu-95', 'U-2', 'UH-60', 'US-2',
               'V-22', 'V-280', 'Vulcan', 'WZ-10', 'WZ-7', 'WZ-9', 'XB-70', 'Y-20', 'YF-23', 'Z-10', 'Z-19']

# Normalize class names (remove special characters, uppercase)

def normalize_name(name):
    return name.replace('-', '').replace('/', '').upper()

# Mapping normalized names → original names

class_name_to_idx = {normalize_name(name): name for name in class_names}

# FUNCTION: PROCESS SINGLE FILE

def process_single_annotation(csv_path, folder_path):
    try:
        df = pd.read_csv(csv_path, low_memory=False)

        image_name = df.iloc[0]['filename']
        img_path = os.path.join(folder_path, image_name + '.jpg')
        if not os.path.exists(img_path):
            img_path = os.path.join(folder_path, image_name + '.png')
        if not os.path.exists(img_path):
            return None

        image = cv2.imread(img_path)
        if image is None:
            return None

        img_h, img_w, _ = image.shape

        results = []
        for _, row in df.iterrows():
            results.append({
                'filename': row['filename'],
                'class_name': row['class'],
                'img_width': img_w,
                'img_height': img_h,
                'bbox_width_px': row['xmax'] - row['xmin'],
                'bbox_height_px': row['ymax'] - row['ymin']
            })
        return results
    except:
        return None

# FUNCTION: PROCESS DATASET USING DASK

def compute_dataset_statistics_dask(folder_path, sample_size=None):
    image_extensions = ('.jpg', '.jpeg', '.png')
    image_files = [f for f in os.listdir(folder_path) if f.endswith(image_extensions)]

    ann_files = [
        os.path.join(folder_path, f.rsplit('.', 1)[0] + '.csv')
        for f in image_files
        if os.path.exists(os.path.join(folder_path, f.rsplit('.', 1)[0] + '.csv'))
    ]

    if sample_size:
        ann_files = random.sample(ann_files, min(sample_size, len(ann_files)))

    print(f"Processing {len(ann_files)} files...")

    npartitions = min(32, len(ann_files))
    bag = db.from_sequence(ann_files, npartitions=npartitions)

    with ProgressBar():
        results = bag.map(lambda x: process_single_annotation(x, folder_path)).compute()

    all_data = []
    for r in results:
        if r:
            all_data.extend(r)

    df = pd.DataFrame(all_data)

    print(f"\nTotal images: {df['filename'].nunique()}")
    print(f"Total boxes: {len(df)}")
    print(f"Classes: {df['class_name'].nunique()}")

    return df

# RUN DATA PROCESSING

df_stats = compute_dataset_statistics_dask(dataset_path, sample_size=2000)

# VISUALIZATIONS

# Class distribution
top = df_stats['class_name'].value_counts().head(20)

plt.figure(figsize=(12,6))
plt.bar(top.index, top.values)
plt.xticks(rotation=45)
plt.title("Top Aircraft Classes")
plt.show()

# BBox distribution
plt.hist(df_stats['bbox_width_px'], bins=50)
plt.title("BBox Width")
plt.show()

plt.hist(df_stats['bbox_height_px'], bins=50)
plt.title("BBox Height")
plt.show()

# OUTLIER REMOVAL (3 STD RULE)

mean_w, std_w = df_stats['bbox_width_px'].mean(), df_stats['bbox_width_px'].std()
mean_h, std_h = df_stats['bbox_height_px'].mean(), df_stats['bbox_height_px'].std()

# Keep only "normal" values

df_clean = df_stats[
    df_stats['bbox_width_px'].between(mean_w - 3*std_w, mean_w + 3*std_w) &
    df_stats['bbox_height_px'].between(mean_h - 3*std_h, mean_h + 3*std_h)
]

print("Cleaned size:", len(df_clean))

# CORRELATION HEATMAP

sns.heatmap(df_clean[['img_width','img_height','bbox_width_px','bbox_height_px']].corr(), annot=True)
plt.show()

# PCA (DIMENSION REDUCTION)

features = df_clean[['img_width','img_height','bbox_width_px','bbox_height_px']]

# Normalize data
scaled = StandardScaler().fit_transform(features)

# Reduce to 2 dimensions
pca = PCA(n_components=2)
pca_fit = pca.fit_transform(scaled)

# Plot PCA result
plt.scatter(pca_fit[:,0], pca_fit[:,1], s=5)
plt.title("PCA")
plt.show()

# INTERACTIVE HISTOGRAM (PLOTLY)
fig = px.histogram(df_clean, x='bbox_width_px', nbins=50)
fig.show()