import clip
import torch
import numpy as np


device = "cuda" if torch.cuda.is_available() else "cpu"

model, _ = clip.load(
    "ViT-B/32",
    device=device
)

model.eval()


imagenet_templates = [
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


@torch.no_grad()
def get_clip_semantic_embedding(classname):

    texts = [
        template.format(classname)
        for template in imagenet_templates
    ]

    tokens = clip.tokenize(texts).to(device)

    embeddings = model.encode_text(tokens)

    # normalize each prompt
    embeddings = embeddings / embeddings.norm(
        dim=-1,
        keepdim=True
    )

    # prompt ensemble
    embedding = embeddings.mean(dim=0)

    # normalize final class embedding
    embedding = embedding / embedding.norm()

    return embedding.cpu().numpy()


# Must be in EXACT miniImageNet global label order:
# 0-63 train, 64-79 val, 80-99 test

class_names = [
    # class name for label 0,
    # class name for label 1,
    # ...
    # class name for label 99
]

assert len(class_names) == 100

mini_attr = np.zeros(
    (100, 512),
    dtype=np.float32
)

for label, classname in enumerate(class_names):

    mini_attr[label] = \
        get_clip_semantic_embedding(classname)


np.save(
    "mini_attr.npy",
    mini_attr
)

print(mini_attr.shape)

print(
    "norm range:",
    np.linalg.norm(mini_attr, axis=1).min(),
    np.linalg.norm(mini_attr, axis=1).max()
)
