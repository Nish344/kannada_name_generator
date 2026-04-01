import kagglehub
import os
import shutil

# Create data/raw directories if they don't exist
os.makedirs('data/raw', exist_ok=True)

print("Downloading dataset from Kaggle...")
path = kagglehub.dataset_download("swarooplr/names-in-kannada")

# Move the specific files we need into our local data/raw folder
shutil.copy(os.path.join(path, 'boynamesKN2'), 'data/raw/boynamesKN2')
shutil.copy(os.path.join(path, 'girlnamesKN2'), 'data/raw/girlnamesKN2')

print("Success! Dataset moved to data/raw/")