#!/usr/bin/env python3
"""P0 reference for StreetCLIP (P7).

StreetCLIP (HF geolocal/StreetCLIP, CC-BY-NC-4.0) is CLIP ViT-L/14-336
fine-tuned for geolocalisation; it holds the same 592 HF CLIPModel
tensors under the same names as openai/clip-vit-large-patch14, in a
torch-zip file, so the pure-torch CLIPVision/CLIPText modules of
make_reference.py load it unchanged (CLIPVision declares its position
embedding as Embedding(257, ...) but the forward uses the weight
directly, so the (577, 1024) StreetCLIP tensor simply replaces it).

Golden dumps under tests/ref/golden/, for the model card's two example
photos and their widget candidate labels (verbatim, "Phillipines"
included):

  streetclip_{name}_preprocessed          (1, 3, 336, 336)  PIL-exact
  streetclip_{name}_vision_block_{0,11,23} (1, 577, 1024)
  streetclip_{name}_image_embedding       (1, 768)
  streetclip_{name}_text_input_ids        (nlabels, 77) int64
  streetclip_{name}_text_embeddings       (nlabels, 768)
  streetclip_{name}_logits                (1, nlabels)
  streetclip_{name}_probs                 (1, nlabels)
  streetclip_{name}_rank_idx              (1, nlabels) int64, full sort
  streetclip_{name}_rank_prob             (1, nlabels)
  streetclip_meta.json                    logit_scale, size, labels

Regenerate with:
  /tmp/opencode/clipcl-venv/bin/python tests/ref/make_streetclip_reference.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_reference import (GOLDEN, CLIPText, CLIPVision,
                            SimpleCLIPTokenizer, pil_preprocess)

ST_DIR = Path('/home/yann/models/streetclip')
IMAGES = [('nagasaki', ST_DIR / 'nagasaki.jpg'),
          ('sanfrancisco', ST_DIR / 'sanfrancisco.jpeg')]
LABELS = {
    'nagasaki': ['China', 'South Korea', 'Japan', 'Phillipines', 'Taiwan',
                 'Vietnam', 'Cambodia'],
    'sanfrancisco': ['San Jose', 'San Diego', 'Los Angeles', 'Las Vegas',
                     'San Francisco', 'Seattle'],
}


def save(name, t):
    arr = t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t)
    np.save(GOLDEN / f'{name}.npy', arr)
    print('  wrote', f'{name}.npy', arr.shape, arr.dtype)


def main():
    GOLDEN.mkdir(parents=True, exist_ok=True)
    sd = torch.load(ST_DIR / 'pytorch_model.bin', map_location='cpu',
                    weights_only=True)
    print('loaded pytorch_model.bin keys:', len(sd))
    vision = CLIPVision(sd).eval()
    text = CLIPText(sd).eval()
    logit_scale = sd['logit_scale']
    print('logit_scale', logit_scale.item())
    tok = SimpleCLIPTokenizer(ST_DIR / 'vocab.json', ST_DIR / 'merges.txt')

    meta = {'logit_scale': float(logit_scale.item()), 'size': 336,
            'labels': LABELS, 'images': [n for n, _ in IMAGES]}
    for name, path in IMAGES:
        img = Image.open(path).convert('RGB')
        px = pil_preprocess(img, 336)
        save(f'streetclip_{name}_preprocessed', px)
        with torch.no_grad():
            emb, caps = vision(px, capture_blocks=(0, 11, 23))
        save(f'streetclip_{name}_image_embedding', emb)
        for k, v in caps.items():
            save(f'streetclip_{name}_vision_{k}', v)
        labels = LABELS[name]
        ids = tok.tokenize(labels, 77)
        save(f'streetclip_{name}_text_input_ids', ids)
        with torch.no_grad():
            temb = text(ids)
        save(f'streetclip_{name}_text_embeddings', temb)
        img_n = F.normalize(emb, dim=-1)
        temb_n = F.normalize(temb, dim=-1)
        logits = logit_scale.exp() * (img_n @ temb_n.t())
        probs = logits.softmax(dim=-1)
        save(f'streetclip_{name}_logits', logits)
        save(f'streetclip_{name}_probs', probs)
        topv, topi = torch.topk(probs, len(labels), dim=1)
        save(f'streetclip_{name}_rank_idx', topi)
        save(f'streetclip_{name}_rank_prob', topv)
        print(' ', name, 'rank:',
              [(labels[i], round(float(p), 4))
               for i, p in zip(topi[0], topv[0])])

    (GOLDEN / 'streetclip_meta.json').write_text(json.dumps(meta, indent=2))
    print('wrote streetclip_meta.json')


if __name__ == '__main__':
    main()
