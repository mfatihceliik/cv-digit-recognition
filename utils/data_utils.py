import os
import zipfile
import shutil
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split
import yaml

def get_config():
    with open('config.yaml', 'r') as f:
        return yaml.safe_load(f)

def prepare_data():
    config = get_config()
    zip_path = config['dataset']['zip_path']
    extract_path = config['dataset']['extract_path']
    
    # Extract zip if not already extracted
    if not os.path.exists(extract_path):
        print(f"Extracting {zip_path} to {extract_path}...")
        os.makedirs(extract_path, exist_ok=True)
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_path)
        print("Extraction complete.")
    
    # Path inside the extracted folder. In Windows PowerShell Compression, 
    # it might create a 'raw' folder inside or extract '0', '1' directly. Let's find where '0' is.
    dataset_root = extract_path
    if os.path.exists(os.path.join(extract_path, 'raw')):
        dataset_root = os.path.join(extract_path, 'raw')
    
    # Set up transformations with basic augmentations
    image_size = config['dataset']['image_size']
    image_mode = config['dataset']['image_mode']
    
    # We use grayscale for MNIST-like sets. ImageFolder uses RGB by default.
    transform_list = []
    if image_mode == "L":
        transform_list.append(transforms.Grayscale(num_output_channels=1))
    
    transform_list.extend([
        transforms.Resize((image_size, image_size)),
        transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.9, 1.1)), # Advanced Data augmentation
        transforms.ToTensor(),
        # Normalize (assuming MNIST-like pixel distributions, configurable later)
        transforms.Normalize((0.5,), (0.5,)) if image_mode == "L" else transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    transform = transforms.Compose(transform_list)
    
    # Load ImageFolder dataset
    full_dataset = datasets.ImageFolder(root=dataset_root, transform=transform)
    
    # Split into train/val
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    batch_size = config['training']['batch_size']
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, full_dataset.classes
