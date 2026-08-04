import os
import json
import pickle
import argparse
import numpy as np
import torch
import clip


# Standard CLIP ImageNet prompt ensemble.
# This is the template set used by the repository's
# get_tiered_imagenet_embedding.py.
IMAGENET_TEMPLATES = [
    'a bad photo of a {}.',
    'a photo of many {}.',
    'a sculpture of a {}.',
    'a photo of the hard to see {}.',
    'a low resolution photo of the {}.',
    'a rendering of a {}.',
    'graffiti of a {}.',
    'a bad photo of the {}.',
    'a cropped photo of the {}.',
    'a tattoo of a {}.',
    'the embroidered {}.',
    'a photo of a hard to see {}.',
    'a bright photo of a {}.',
    'a photo of a clean {}.',
    'a photo of a dirty {}.',
    'a dark photo of the {}.',
    'a drawing of a {}.',
    'a photo of my {}.',
    'the plastic {}.',
    'a photo of the cool {}.',
    'a close-up photo of a {}.',
    'a black and white photo of the {}.',
    'a painting of the {}.',
    'a painting of a {}.',
    'a pixelated photo of the {}.',
    'a sculpture of the {}.',
    'a bright photo of the {}.',
    'a cropped photo of a {}.',
    'a plastic {}.',
    'a photo of the dirty {}.',
    'a jpeg corrupted photo of a {}.',
    'a blurry photo of the {}.',
    'a photo of the {}.',
    'a good photo of the {}.',
    'a rendering of the {}.',
    'a {} in a video game.',
    'a photo of one {}.',
    'a doodle of a {}.',
    'a close-up photo of the {}.',
    'a photo of a {}.',
    'the origami {}.',
    'the {} in a video game.',
    'a sketch of a {}.',
    'a doodle of the {}.',
    'a origami {}.',
    'a low resolution photo of a {}.',
    'the toy {}.',
    'a rendition of the {}.',
    'a photo of the clean {}.',
    'a photo of a large {}.',
    'a rendition of a {}.',
    'a photo of a nice {}.',
    'a photo of a weird {}.',
    'a blurry photo of a {}.',
    'a cartoon {}.',
    'art of a {}.',
    'a sketch of the {}.',
    'a embroidered {}.',
    'a pixelated photo of a {}.',
    'itap of the {}.',
    'a jpeg corrupted photo of the {}.',
    'a good photo of a {}.',
    'a plushie {}.',
    'a photo of the nice {}.',
    'a photo of the small {}.',
    'a photo of the weird {}.',
    'the cartoon {}.',
    'art of the {}.',
    'a drawing of the {}.',
    'a photo of the large {}.',
    'a black and white photo of a {}.',
    'the plushie {}.',
    'a dark photo of a {}.',
    'itap of a {}.',
    'graffiti of the {}.',
    'a toy {}.',
    'itap of my {}.',
    'a photo of a cool {}.',
    'a photo of a small {}.',
    'a tattoo of the {}.',
]


SPLITS = [
    'train_phase_train',
    'val',
    'test',
]


def load_miniimagenet_mapping(split_dir):
    """
    Returns:
        cat_to_label:
            dict mapping miniImageNet category identifiers
            (normally ImageNet synsets such as n02108551)
            to global labels 0..99.
    """

    cat_to_label = {}

    for split in SPLITS:
        filename = os.path.join(
            split_dir,
            f'miniImageNet_category_split_{split}.pickle'
        )

        print(f'Loading {filename}')

        with open(filename, 'rb') as f:
            pack = pickle.load(f, encoding='latin1')

        if 'catname2label' not in pack:
            raise KeyError(
                f'{filename} does not contain "catname2label". '
                f'Keys are: {pack.keys()}'
            )

        mapping = pack['catname2label']

        for catname, label in mapping.items():

            # Handle possible byte strings in old Python2 pickles.
            if isinstance(catname, bytes):
                catname = catname.decode('utf-8')

            label = int(label)

            if catname in cat_to_label:
                assert cat_to_label[catname] == label

            cat_to_label[catname] = label

    if len(cat_to_label) != 100:
        raise RuntimeError(
            f'Expected 100 miniImageNet classes, '
            f'found {len(cat_to_label)}'
        )

    labels = sorted(cat_to_label.values())

    if labels != list(range(100)):
        raise RuntimeError(
            'Labels are not exactly 0..99.\n'
            f'Found: {labels}'
        )

    return cat_to_label


def load_imagenet_class_index(filename):
    """
    Load standard ImageNet class-index JSON.

    Expected structure:

        {
            "0": ["n01440764", "tench"],
            "1": ["n01443537", "goldfish"],
            ...
        }

    Returns:
        synset_to_name["n01440764"] = "tench"
    """

    with open(filename, 'r') as f:
        data = json.load(f)

    synset_to_name = {}

    for _, value in data.items():
        synset, classname = value

        # torchvision's names may contain underscores.
        classname = classname.replace('_', ' ')

        synset_to_name[synset] = classname

    return synset_to_name


@torch.no_grad()
def clip_class_embedding(
    classname,
    model,
    device,
    templates=IMAGENET_TEMPLATES
):
    """
    Implements the CLIP prompt ensembling used by the repository:

        1. instantiate all prompts
        2. CLIP text encode
        3. L2 normalize every prompt embedding
        4. average embeddings
        5. L2 normalize the average
    """

    texts = [
        template.format(classname)
        for template in templates
    ]

    tokens = clip.tokenize(texts).to(device)

    embeddings = model.encode_text(tokens).float()

    # Normalize each prompt embedding.
    embeddings /= embeddings.norm(
        dim=-1,
        keepdim=True
    )

    # Average prompt embeddings.
    embedding = embeddings.mean(dim=0)

    # Normalize final class embedding.
    embedding /= embedding.norm()

    return embedding.cpu().numpy().astype(np.float32)


def main(args):

    device = (
        'cuda'
        if torch.cuda.is_available()
        else 'cpu'
    )

    print('Device:', device)

    # -------------------------------------------------
    # 1. Read EXACT miniImageNet label mapping
    # -------------------------------------------------

    cat_to_label = load_miniimagenet_mapping(
        args.split_dir
    )

    # -------------------------------------------------
    # 2. Resolve ImageNet synsets to semantic names
    # -------------------------------------------------

    synset_to_name = load_imagenet_class_index(
        args.imagenet_class_index
    )

    # -------------------------------------------------
    # 3. Load the exact CLIP model used by the authors
    # -------------------------------------------------

    print('Loading CLIP ViT-B/32...')

    model, _ = clip.load(
        'ViT-B/32',
        device=device
    )

    model.eval()

    # CLIP ViT-B/32 text embedding dimension = 512.
    attr_matrix = np.zeros(
        (100, 512),
        dtype=np.float32
    )

    metadata = {}

    # Sort by global miniImageNet label.
    ordered_classes = sorted(
        cat_to_label.items(),
        key=lambda x: x[1]
    )

    # -------------------------------------------------
    # 4. Generate embeddings
    # -------------------------------------------------

    for catname, label in ordered_classes:

        # In the standard miniImageNet files,
        # catname should normally be a WordNet synset.
        if catname in synset_to_name:

            classname = synset_to_name[catname]

        else:

            # Useful diagnostic if the pickle contains
            # human-readable names rather than synsets.
            print(
                f'WARNING: "{catname}" not found as '
                'an ImageNet synset.'
            )

            classname = catname.replace('_', ' ')

        print(
            f'{label:3d}: '
            f'{catname:12s} -> {classname}'
        )

        embedding = clip_class_embedding(
            classname,
            model,
            device
        )

        attr_matrix[label] = embedding

        metadata[label] = {
            'category': catname,
            'classname': classname,
        }

    # -------------------------------------------------
    # 5. Validation
    # -------------------------------------------------

    norms = np.linalg.norm(
        attr_matrix,
        axis=1
    )

    print()
    print('Matrix shape:', attr_matrix.shape)

    print(
        'Norm range:',
        norms.min(),
        norms.max()
    )

    assert attr_matrix.shape == (100, 512)

    assert np.allclose(
        norms,
        1.0,
        atol=1e-4
    ), 'Some semantic embeddings are not unit-normalized.'

    # Check for accidentally missing rows.
    assert not np.any(
        np.all(attr_matrix == 0, axis=1)
    )

    # -------------------------------------------------
    # 6. Save
    # -------------------------------------------------

    np.save(
        args.output,
        attr_matrix
    )

    metadata_file = (
        os.path.splitext(args.output)[0]
        + '_classes.json'
    )

    with open(metadata_file, 'w') as f:
        json.dump(
            metadata,
            f,
            indent=2
        )

    print()
    print('Saved:', args.output)

    print(
        'Saved class mapping:',
        metadata_file
    )


if __name__ == '__main__':

    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--split-dir',
        required=True,
        help=(
            'Directory containing '
            'miniImageNet_category_split_*.pickle'
        )
    )

    parser.add_argument(
        '--imagenet-class-index',
        required=True,
        help='Path to imagenet_class_index.json'
    )

    parser.add_argument(
        '--output',
        default='mini_attr.npy'
    )

    args = parser.parse_args()

    main(args)
