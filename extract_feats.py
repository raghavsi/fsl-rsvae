import h5py
import torch
from tqdm import tqdm


def save_features(model, data_loader, outfile):

    model.eval()

    # Resolve encoder
    if isinstance(model, torch.nn.DataParallel):
        encoder = model.module.encoder
    else:
        encoder = model.encoder

    device = next(encoder.parameters()).device

    max_count = len(data_loader.dataset)

    with h5py.File(outfile, 'w') as f:

        all_labels = f.create_dataset(
            'all_labels',
            shape=(max_count,),
            dtype='i'
        )

        all_feats = None
        count = 0

        with torch.no_grad():

            for images, labels in tqdm(
                data_loader,
                desc='Extracting features'
            ):

                images = images.to(
                    device,
                    non_blocking=True
                )

                feats = encoder(images)

                # Flatten only if required by encoder output
                if feats.ndim > 2:
                    feats = torch.flatten(feats, 1)

                feats = feats.detach().cpu().numpy()
                labels = labels.detach().cpu().numpy()

                if all_feats is None:

                    all_feats = f.create_dataset(
                        'all_feats',
                        shape=(max_count, feats.shape[1]),
                        dtype='f'
                    )

                b = feats.shape[0]

                all_feats[count:count+b] = feats
                all_labels[count:count+b] = labels

                count += b

        count_var = f.create_dataset(
            'count',
            shape=(1,),
            dtype='i'
        )

        count_var[0] = count

    print(
        f'Saved {count} features '
        f'to {outfile}'
    )
