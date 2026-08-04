# extract_features_dino.py

import os
import argparse
import pickle

import h5py
import numpy as np
import torch

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from transformers import AutoImageProcessor, AutoModel
from torchvision import transforms

@torch.no_grad()
def save_features(model, data_loader, outfile):
    """
    Extract DINO features and save them to an HDF5 file.

    Expected data_loader output:
        images, labels

    Saves:
        all_feats  : [N, D]
        all_labels : [N]
        count      : number of valid entries

    For facebook/dinov2-base:
        D = 768
    """

    device = next(model.parameters()).device
    model.eval()

    os.makedirs(os.path.dirname(outfile) or ".", exist_ok=True)

    all_features = []
    all_labels = []

    for batch_idx, (images, labels) in enumerate(data_loader):

        images = images.to(device, non_blocking=True)

        # DINO / DINOv2 forward
        outputs = model(pixel_values=images)

        # Global image representation = CLS token
        #
        # outputs.last_hidden_state:
        #     [B, 1 + num_patches, D]
        #
        # features:
        #     [B, D]
        features = outputs.last_hidden_state[:, 0, :]

        features = (features.detach().float().cpu().numpy())

        labels = (labels.detach().cpu().numpy())

        all_features.append(features)
        all_labels.append(labels)

        if batch_idx % 20 == 0:
            print(f"Processed batch "
                  f"{batch_idx}/{len(data_loader)}")

    # Combine batches
    all_features = np.concatenate(all_features, axis=0).astype(np.float32)

    all_labels = np.concatenate(all_labels, axis=0).astype(np.int64)

    count = len(all_labels)

    print()
    print("Features:", all_features.shape)
    print("Labels:  ", all_labels.shape)
    print("Count:   ", count)

    # Save in the HDF5 format expected by R-SVAE
    with h5py.File(outfile, "w") as f:

        f.create_dataset("all_feats", data=all_features, dtype="float32")

        f.create_dataset("all_labels", data=all_labels, dtype="int64")

        f.create_dataset("count", data=count)

    print(f"Saved features to: {outfile}")


class MiniImageNetDataset(Dataset):
    """
    Reads one of the miniImageNet pickle files used by R-SVAE.

    The processor is applied here so the DataLoader directly
    returns DINO-ready pixel_values.
    """

    def __init__(self, pickle_file, processor):

        with open(pickle_file, "rb") as f:
            data = pickle.load(f, encoding="latin1")

        print("Pickle keys:", data.keys())

        # -------------------------------------------------
        # Locate images
        # -------------------------------------------------

        if "data" in data:
            self.images = data["data"]

        elif "image_data" in data:
            self.images = data["image_data"]

        else:
            raise KeyError("Cannot find image array. "
                           f"Available keys: {list(data.keys())}")

        # -------------------------------------------------
        # Locate labels
        # -------------------------------------------------

        if "labels" in data:
            self.labels = data["labels"]

        elif "label" in data:
            self.labels = data["label"]

        else:
            raise KeyError("Cannot find labels. "
                           f"Available keys: {list(data.keys())}")

        self.processor = processor

        print("Images:", np.asarray(self.images).shape)

        print("Labels:", np.asarray(self.labels).shape)

        print("Number of classes:", len(np.unique(self.labels)))

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):

        image = self.images[index]

        # Convert numpy image to PIL
        if not isinstance(image, Image.Image):

            image = np.asarray(image)

            if image.dtype != np.uint8:

                if image.max() <= 1.0:
                    image = image * 255.0

                image = image.astype(np.uint8)

            image = Image.fromarray(image)

        # # DINO-specific resize/crop/normalization
        # inputs = self.processor(images=image, return_tensors="pt")

        # # Remove processor's batch dimension:
        # # [1,3,H,W] -> [3,H,W]
        # pixel_values = (inputs["pixel_values"].squeeze(0))
        image_size = 224
        norm_params = {'mean': [0.485, 0.456, 0.406],
                       'std': [0.229, 0.224, 0.225]}
        normalize = transforms.Normalize(**norm_params)
        default_transform = transforms.Compose([
            transforms.Resize(image_size),
            transforms.ToTensor(),
            normalize,  
        ])
        pixel_values =  default_transform(image)
        label = int(self.labels[index])

        return pixel_values, label


def main():

    parser = argparse.ArgumentParser(
        description=("Extract frozen DINO/DINOv2 features "
                     "from miniImageNet pickle"))

    parser.add_argument("--input",
                        required=True,
                        help="Path to miniImageNet pickle")

    parser.add_argument("--output", required=True, help="Output HDF5 file")

    parser.add_argument("--model",
                        default="facebook/dinov2-base",
                        help="Hugging Face DINO model name")

    parser.add_argument("--batch-size", type=int, default=128)

    parser.add_argument("--workers", type=int, default=8)

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Device:", device)
    print("Loading:", args.model)

    # -------------------------------------------------
    # Load DINO
    # -------------------------------------------------

    processor = AutoImageProcessor.from_pretrained(args.model)

    model = AutoModel.from_pretrained(args.model)

    model = model.to(device)
    model.eval()

    print("Feature dimension:", model.config.hidden_size)

    # -------------------------------------------------
    # Dataset / loader
    # -------------------------------------------------

    dataset = MiniImageNetDataset(args.input, processor)

    data_loader = DataLoader(dataset,
                             batch_size=args.batch_size,
                             shuffle=False,
                             num_workers=args.workers,
                             pin_memory=True)

    # -------------------------------------------------
    # Extract and save
    # -------------------------------------------------

    save_features(model, data_loader, args.output)


if __name__ == "__main__":
    main()
