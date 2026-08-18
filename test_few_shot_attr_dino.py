# test_few_shot_attr_dino.py

import argparse
import yaml
import os

import numpy as np
import scipy.stats

import torch
import torch.nn.functional as F

from tqdm import tqdm
from torch.utils.data import DataLoader
from transformers import AutoImageProcessor, AutoModel

import datasets
import utils
import utils.few_shot as fs

from datasets.samplers import CategoriesSampler
from train_vae import get_vae_center
from torchvision.transforms.functional import to_pil_image

# ------------------------------------------------------------
# Confidence interval
# ------------------------------------------------------------


def mean_confidence_interval(data, confidence=0.95):

    a = np.asarray(data, dtype=np.float64)
    n = len(a)

    if n <= 1:
        return 0.0

    se = scipy.stats.sem(a)

    return se * scipy.stats.t.ppf((1 + confidence) / 2., n - 1)
def preprocess_for_dino(images, processor):

    # images:
    # [N, 3, H, W]

    # Resize to processor expected size.
    size = processor.size

    if "height" in size:
        h = size["height"]
        w = size["width"]
    elif "shortest_edge" in size:
        h = size["shortest_edge"]
        w = size["shortest_edge"]
    else:
        h = 224
        w = 224

    images = F.interpolate(images,
                           size=(h, w),
                           mode="bicubic",
                           align_corners=False)

    mean = torch.tensor(processor.image_mean,
                        device=images.device,
                        dtype=images.dtype).view(1, 3, 1, 1)

    std = torch.tensor(processor.image_std,
                       device=images.device,
                       dtype=images.dtype).view(1, 3, 1, 1)

    images = (images - mean) / std

    return images


# ------------------------------------------------------------
# Frozen DINO feature extraction
# ------------------------------------------------------------


@torch.no_grad()
def dino_features(model, images):

    outputs = model(pixel_values=images)

    # DINOv2 global CLS representation
    feats = outputs.last_hidden_state[:, 0, :]

    return feats



# ------------------------------------------------------------
# Main
# ------------------------------------------------------------


def main(config):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ========================================================
    # Dataset
    # ========================================================

    dataset = datasets.make(config["dataset"], split="test",augment=None,image_size=224)

    utils.log("dataset: {} (x{}), {}".format(dataset[0][0].shape, len(dataset),
                                             dataset.n_classes))

    n_way = 2 if args.sauc else 5

    n_shot = args.shot
    n_query = 15

    n_batch = 200
    ep_per_batch = 4

    batch_sampler = CategoriesSampler(dataset.label,
                                      n_batch,
                                      n_way,
                                      n_shot + n_query,
                                      ep_per_batch=ep_per_batch)

    loader = DataLoader(dataset,
                        batch_sampler=batch_sampler,
                        num_workers=8,
                        pin_memory=True)
    
    
    # ========================================================
    # Frozen DINO
    # ========================================================

    print("Loading frozen DINO:", args.dino_model)

    processor = AutoImageProcessor.from_pretrained(args.dino_model)
    
    dino = AutoModel.from_pretrained(args.dino_model).to(device)

    dino.eval()

    for param in dino.parameters():
        param.requires_grad = False

    feat_dim = dino.config.hidden_size

    print("DINO feature dimension:", feat_dim)

    # ========================================================
    # VAE centers
    #
    # These MUST have been trained from features extracted
    # using exactly the same DINO model.
    # ========================================================

    feats_dir  = os.path.dirname(config['load'])+'/features/'#args.feats_dir

    print("Loading VAE centers from:", feats_dir)

    vae_center = get_vae_center(feats_dir, split="test",dim=feat_dim)

    # Convert once if numpy
    if isinstance(vae_center, np.ndarray):

        vae_center = torch.from_numpy(vae_center).float()

    print("VAE centers shape:", vae_center.shape)

    assert vae_center.shape[-1] == feat_dim, (
        f"VAE center dim = {vae_center.shape[-1]}, "
        f"DINO dim = {feat_dim}. "
        "They must be in the same feature space.")

    # ========================================================
    # Evaluation
    # ========================================================

    test_epochs = args.test_epochs

    np.random.seed(666)
    torch.manual_seed(666)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(666)

    acc_support_all = []
    acc_aug_all = []

    for epoch in range(1, test_epochs + 1):

        for data, label in tqdm(loader, leave=False):

            # ------------------------------------------------
            # Original episodic split
            #
            # x_shot:
            # [ep_per_batch, n_way, n_shot, C, H, W]
            #
            # x_query:
            # [ep_per_batch, n_way*n_query, C, H, W]
            # ------------------------------------------------

            x_shot, x_query = fs.split_shot_query(data.to(device),
                                                  n_way,
                                                  n_shot,
                                                  n_query,
                                                  ep_per_batch=ep_per_batch)
            #print(x_shot.shape, n_way, n_shot,ep_per_batch,n_query)

            shot_shape = x_shot.shape
            query_shape = x_query.shape

            # ------------------------------------------------
            # Flatten images so DINO sees ordinary batches
            # ------------------------------------------------

            shot_images = x_shot.reshape(-1, *x_shot.shape[-3:])

            query_images = x_query.reshape(-1, *x_query.shape[-3:])

            # ------------------------------------------------
            # DINO preprocessing
            # ------------------------------------------------
            import time
            _start_time = time.perf_counter()
            #print('tic')
            
            #pil_images = [to_pil_image(img.cpu()) for img in shot_images]
            # inputs = processor(images=pil_images,return_tensors="pt" )
            # shot_pixel_values = inputs["pixel_values"].to(device)
            
            # #print('toc',time.perf_counter() - _start_time)
            # pil_images = [to_pil_image(img.cpu()) for img in query_images]
            # inputs = processor(images=pil_images,return_tensors="pt" )
            # query_pixel_values = inputs["pixel_values"].to(device)
            #print(torch.mean(shot_pixel_values), torch.std(shot_pixel_values),shot_pixel_values.shape)
            
            #shot_images = preprocess_for_dino(shot_images, processor)

            #query_images = preprocess_for_dino(query_images, processor)
            #print('a',shot_images.shape)
            # ------------------------------------------------
            # Frozen DINO features
            # ------------------------------------------------

            with torch.no_grad():
                _start_time = time.perf_counter()
                #print('ticed')
                #outputs = dino(pixel_values=shot_pixel_values)
                #print('toced',time.perf_counter() - _start_time)
                #shot_feats = outputs.last_hidden_state[:,0,:]  
                shot_feats = dino_features(dino, shot_images)
                #outputs = dino(pixel_values=query_pixel_values)
                #query_feats = outputs.last_hidden_state[:,0,:]  
                query_feats = dino_features(dino, query_images)
            #print('b',shot_feats.shape)
            # ------------------------------------------------
            # Restore episodic feature shapes
            #
            # support:
            # [E, N, K, D]
            #
            # query:
            # [E, N*Q, D]
            # ------------------------------------------------

            shot_feats = shot_feats.reshape(ep_per_batch, n_way, n_shot,
                                            feat_dim)

            query_feats = query_feats.reshape(ep_per_batch, n_way * n_query,
                                              feat_dim)

            # ------------------------------------------------
            # Standard support prototype
            # ------------------------------------------------

            support_proto = torch.mean(shot_feats, dim=2)

            # [E, N, D]

            # ------------------------------------------------
            # Get global miniImageNet class labels.
            #
            # Same logic as original test_few_shot_attr.py.
            # ------------------------------------------------

            label_real = label.view(ep_per_batch, n_way, -1)[:, :, 0]

            vae_feats = vae_center[label_real].to(device)

            # [E, N, D]

            # =================================================
            # BASELINE:
            # DINO support prototype only
            # =================================================

            proto_support = F.normalize(support_proto, dim=-1)

            query_norm = F.normalize(query_feats, dim=-1)

            logits_support = torch.matmul(query_norm,
                                          proto_support.transpose(-2, -1))

            logits_support = logits_support.reshape(-1, n_way)

            # =================================================
            # R-SVAE AUGMENTED:
            #
            # Preserve original paper/code weighting:
            #
            # n_shot support observations + 1 generated center
            #
            # p = K/(K+1) * support_mean
            #       + 1/(K+1) * vae_center
            # =================================================

            proto_aug = (support_proto * (n_shot / (n_shot + 1.0)) +
                         vae_feats * (1.0 / (n_shot + 1.0)))

            proto_aug = F.normalize(proto_aug, dim=-1)

            #logits_aug = torch.matmul(query_norm, proto_aug.transpose(-2, -1))

            #logits_aug = logits_aug.reshape(-1, n_way)
            logits_aug = utils.compute_logits(
                       query_feats, proto_aug, metric='dot' ).view(-1, n_way)
            # ------------------------------------------------
            # Ground-truth episodic labels
            # ------------------------------------------------

            ep_label = fs.make_nk_label(n_way,
                                        n_query,
                                        ep_per_batch=ep_per_batch).to(device)

            # ------------------------------------------------
            # Accuracy
            # ------------------------------------------------

            acc_support = utils.compute_acc(logits_support, ep_label)

            acc_aug = utils.compute_acc(logits_aug, ep_label)

            acc_support_all.append(acc_support)

            acc_aug_all.append(acc_aug)

        print("\nEpoch {}:".format(epoch))

        print("DINO support only: "
              "{:.2f} +- {:.2f}%".format(
                  np.mean(acc_support_all) * 100,
                  mean_confidence_interval(acc_support_all) * 100))

        print("DINO support + VAE: "
              "{:.2f} +- {:.2f}%".format(
                  np.mean(acc_aug_all) * 100,
                  mean_confidence_interval(acc_aug_all) * 100))


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--config", default="./configs/test_few_shot.yaml")

    parser.add_argument("--shot", type=int, default=1)

    parser.add_argument("--test-epochs", type=int, default=10)

    parser.add_argument("--sauc", action="store_true")

    parser.add_argument("--gpu", default="0")

    parser.add_argument("--dino-model", default="facebook/dinov2-base")

    # parser.add_argument("--feats-dir",
    #                     required=True,
    #                     help=("Directory containing the VAE outputs/centers "
    #                           "trained on DINO features"))

    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    config = yaml.load(open(args.config, "r"), Loader=yaml.FullLoader)

    main(config)
