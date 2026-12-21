#!/usr/bin/env python3
"""P0 reference dumps for clip_opencl.

Runs on CPU with torch + safetensors + PIL only (no transformers).
Produces golden tensors/JSON under tests/ref/golden/.

Usage:
  /tmp/opencode/clipcl-venv/bin/python tests/ref/make_reference.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "tests" / "ref" / "golden"
CLIP_DIR = Path("/home/yann/dev/clip-vit-large-patch14")
GEOCLIP_DIR = Path("/home/yann/dev/geo-clip")

# P0 images: Kauai + 3 photos from ~/RSDATA (real jpg photos)
IMAGES = [
    ("kauai", str(GEOCLIP_DIR / "geoclip/images/Kauai.png")),
    ("thinkgeo_7406", "/home/yann/RSDATA/benchmarks/ThinkGeo/image/7406.jpg"),
    ("thinkgeo_40115", "/home/yann/RSDATA/benchmarks/ThinkGeo/image/40115.jpg"),
    ("tanager_kanpur", "/home/yann/RSDATA/STAC/Tanager_Kanpur/thumbnails/20250321_054913_Tanager_Kanpur.jpg"),
]

TEXT_PROMPTS = [
    "a photo of a street",
    "a photo of a beach",
    "a photo of a mountain",
    "Paris, France",
    "New York City, United States",
]


def load_safetensors(path: Path) -> dict[str, torch.Tensor]:
    out = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        for k in f.keys():
            out[k] = f.get_tensor(k)
    return out


def quick_gelu(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(1.702 * x)


class CLIPAttention(torch.nn.Module):
    def __init__(self, width: int, heads: int, causal: bool):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.scale = self.head_dim ** -0.5
        self.causal = causal
        self.q_proj = torch.nn.Linear(width, width)
        self.k_proj = torch.nn.Linear(width, width)
        self.v_proj = torch.nn.Linear(width, width)
        self.out_proj = torch.nn.Linear(width, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.heads, self.head_dim).transpose(1, 2)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        if self.causal:
            mask = torch.full((T, T), float("-inf"), dtype=attn.dtype, device=attn.device)
            mask = torch.triu(mask, diagonal=1)
            attn = attn + mask
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, T, C)
        return self.out_proj(out)


class CLIPMLP(torch.nn.Module):
    def __init__(self, width: int, intermediate: int):
        super().__init__()
        self.fc1 = torch.nn.Linear(width, intermediate)
        self.fc2 = torch.nn.Linear(intermediate, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(quick_gelu(self.fc1(x)))


class CLIPBlock(torch.nn.Module):
    def __init__(self, width: int, heads: int, intermediate: int, causal: bool):
        super().__init__()
        self.layer_norm1 = torch.nn.LayerNorm(width, eps=1e-5)
        self.self_attn = CLIPAttention(width, heads, causal)
        self.layer_norm2 = torch.nn.LayerNorm(width, eps=1e-5)
        self.mlp = CLIPMLP(width, intermediate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.layer_norm1(x))
        x = x + self.mlp(self.layer_norm2(x))
        return x


class CLIPVision(torch.nn.Module):
    def __init__(self, sd: dict[str, torch.Tensor]):
        super().__init__()
        w = sd["vision_model.embeddings.class_embedding"].shape[0]
        self.class_embedding = torch.nn.Parameter(sd["vision_model.embeddings.class_embedding"])
        self.patch_embedding = torch.nn.Conv2d(3, w, kernel_size=14, stride=14, bias=False)
        self.patch_embedding.weight = torch.nn.Parameter(sd["vision_model.embeddings.patch_embedding.weight"])
        self.position_embedding = torch.nn.Embedding(257, w)
        self.position_embedding.weight = torch.nn.Parameter(sd["vision_model.embeddings.position_embedding.weight"])
        self.pre_layrnorm = torch.nn.LayerNorm(w, eps=1e-5)
        self.pre_layrnorm.weight = torch.nn.Parameter(sd["vision_model.pre_layrnorm.weight"])
        self.pre_layrnorm.bias = torch.nn.Parameter(sd["vision_model.pre_layrnorm.bias"])
        self.blocks = torch.nn.ModuleList([
            CLIPBlock(w, 16, 4096, causal=False) for _ in range(24)
        ])
        for i, b in enumerate(self.blocks):
            p = f"vision_model.encoder.layers.{i}."
            b.layer_norm1.weight = torch.nn.Parameter(sd[p+"layer_norm1.weight"])
            b.layer_norm1.bias = torch.nn.Parameter(sd[p+"layer_norm1.bias"])
            b.layer_norm2.weight = torch.nn.Parameter(sd[p+"layer_norm2.weight"])
            b.layer_norm2.bias = torch.nn.Parameter(sd[p+"layer_norm2.bias"])
            b.self_attn.q_proj.weight = torch.nn.Parameter(sd[p+"self_attn.q_proj.weight"])
            b.self_attn.q_proj.bias = torch.nn.Parameter(sd[p+"self_attn.q_proj.bias"])
            b.self_attn.k_proj.weight = torch.nn.Parameter(sd[p+"self_attn.k_proj.weight"])
            b.self_attn.k_proj.bias = torch.nn.Parameter(sd[p+"self_attn.k_proj.bias"])
            b.self_attn.v_proj.weight = torch.nn.Parameter(sd[p+"self_attn.v_proj.weight"])
            b.self_attn.v_proj.bias = torch.nn.Parameter(sd[p+"self_attn.v_proj.bias"])
            b.self_attn.out_proj.weight = torch.nn.Parameter(sd[p+"self_attn.out_proj.weight"])
            b.self_attn.out_proj.bias = torch.nn.Parameter(sd[p+"self_attn.out_proj.bias"])
            b.mlp.fc1.weight = torch.nn.Parameter(sd[p+"mlp.fc1.weight"])
            b.mlp.fc1.bias = torch.nn.Parameter(sd[p+"mlp.fc1.bias"])
            b.mlp.fc2.weight = torch.nn.Parameter(sd[p+"mlp.fc2.weight"])
            b.mlp.fc2.bias = torch.nn.Parameter(sd[p+"mlp.fc2.bias"])
        self.post_layernorm = torch.nn.LayerNorm(w, eps=1e-5)
        self.post_layernorm.weight = torch.nn.Parameter(sd["vision_model.post_layernorm.weight"])
        self.post_layernorm.bias = torch.nn.Parameter(sd["vision_model.post_layernorm.bias"])
        self.visual_projection = torch.nn.Parameter(sd["visual_projection.weight"])  # (768,1024)

    def forward(self, pixel_values: torch.Tensor, capture_blocks=(0, 11, 23)):
        B = pixel_values.shape[0]
        x = self.patch_embedding(pixel_values)  # (B,1024,16,16)
        x = x.flatten(2).transpose(1, 2)  # (B,256,1024)
        cls = self.class_embedding.view(1, 1, -1).expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)  # (B,257,1024)
        pos = self.position_embedding.weight.unsqueeze(0)
        x = x + pos
        x = self.pre_layrnorm(x)
        captured = {}
        for i, b in enumerate(self.blocks):
            x = b(x)
            if i in capture_blocks:
                captured[f"block_{i}"] = x.detach().cpu()
        x = self.post_layernorm(x[:, 0, :])  # class token
        embed = x @ self.visual_projection.t()  # (B,768)
        return embed, captured


class CLIPText(torch.nn.Module):
    def __init__(self, sd: dict[str, torch.Tensor]):
        super().__init__()
        w = 768
        self.token_embedding = torch.nn.Embedding(49408, w)
        self.token_embedding.weight = torch.nn.Parameter(sd["text_model.embeddings.token_embedding.weight"])
        self.position_embedding = torch.nn.Embedding(77, w)
        self.position_embedding.weight = torch.nn.Parameter(sd["text_model.embeddings.position_embedding.weight"])
        self.blocks = torch.nn.ModuleList([CLIPBlock(w, 12, 3072, causal=True) for _ in range(12)])
        for i, b in enumerate(self.blocks):
            p = f"text_model.encoder.layers.{i}."
            b.layer_norm1.weight = torch.nn.Parameter(sd[p+"layer_norm1.weight"])
            b.layer_norm1.bias = torch.nn.Parameter(sd[p+"layer_norm1.bias"])
            b.layer_norm2.weight = torch.nn.Parameter(sd[p+"layer_norm2.weight"])
            b.layer_norm2.bias = torch.nn.Parameter(sd[p+"layer_norm2.bias"])
            b.self_attn.q_proj.weight = torch.nn.Parameter(sd[p+"self_attn.q_proj.weight"])
            b.self_attn.q_proj.bias = torch.nn.Parameter(sd[p+"self_attn.q_proj.bias"])
            b.self_attn.k_proj.weight = torch.nn.Parameter(sd[p+"self_attn.k_proj.weight"])
            b.self_attn.k_proj.bias = torch.nn.Parameter(sd[p+"self_attn.k_proj.bias"])
            b.self_attn.v_proj.weight = torch.nn.Parameter(sd[p+"self_attn.v_proj.weight"])
            b.self_attn.v_proj.bias = torch.nn.Parameter(sd[p+"self_attn.v_proj.bias"])
            b.self_attn.out_proj.weight = torch.nn.Parameter(sd[p+"self_attn.out_proj.weight"])
            b.self_attn.out_proj.bias = torch.nn.Parameter(sd[p+"self_attn.out_proj.bias"])
            b.mlp.fc1.weight = torch.nn.Parameter(sd[p+"mlp.fc1.weight"])
            b.mlp.fc1.bias = torch.nn.Parameter(sd[p+"mlp.fc1.bias"])
            b.mlp.fc2.weight = torch.nn.Parameter(sd[p+"mlp.fc2.weight"])
            b.mlp.fc2.bias = torch.nn.Parameter(sd[p+"mlp.fc2.bias"])
        self.final_layer_norm = torch.nn.LayerNorm(w, eps=1e-5)
        self.final_layer_norm.weight = torch.nn.Parameter(sd["text_model.final_layer_norm.weight"])
        self.final_layer_norm.bias = torch.nn.Parameter(sd["text_model.final_layer_norm.bias"])
        self.text_projection = torch.nn.Parameter(sd["text_projection.weight"])  # (768,768)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, T = input_ids.shape
        pos = torch.arange(T, device=input_ids.device).unsqueeze(0)
        x = self.token_embedding(input_ids) + self.position_embedding(pos)
        for b in self.blocks:
            x = b(x)
        x = self.final_layer_norm(x)
        # pooled at end-token position (argmax of input_ids) - legacy CLIP behavior
        eot = input_ids.argmax(dim=-1)
        x = x[torch.arange(B), eot]
        embed = x @ self.text_projection.t()
        return embed

# --- simple CLIP BPE tokenizer (enough for reference prompts) ---
import gzip, regex as re_mod

def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~")+1))+list(range(ord("¡"), ord("¬")+1))+list(range(ord("®"), ord("ÿ")+1))
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b); cs.append(2**8+n); n+=1
    cs = [chr(n) for n in cs]
    return dict(zip(bs, cs))

def get_pairs(word):
    pairs=set()
    prev=word[0]
    for ch in word[1:]:
        pairs.add((prev,ch)); prev=ch
    return pairs

class SimpleCLIPTokenizer:
    def __init__(self, vocab_path: Path, merges_path: Path):
        with open(vocab_path) as f:
            self.encoder = json.load(f)
        self.decoder = {v:k for k,v in self.encoder.items()}
        merges = open(merges_path).read().strip().split('\n')[1:48895-256*2+2] if False else None
        # read merges properly: skip header line
        lines = open(merges_path).read().strip().split('\n')
        # first line is "#version: 0.2" or similar; merges follow
        merge_lines = lines[1:1+49152-256-2+1]
        # actual count in file is 48894 merges after header = 48895 lines total
        merge_lines = [l for l in lines[1:] if l]
        merges = [tuple(l.split()) for l in merge_lines]
        self.bpe_ranks = dict(zip(merges, range(len(merges))))
        self.byte_encoder = bytes_to_unicode()
        self.byte_decoder = {v:k for k,v in self.byte_encoder.items()}
        self.pat = re_mod.compile(r"""<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+""", re_mod.IGNORECASE)
        self.cache = {'<|startoftext|>':'<|startoftext|>','<|endoftext|>':'<|endoftext|>'}

    def bpe(self, token):
        if token in self.cache: return self.cache[token]
        word = tuple(token[:-1]) + (token[-1]+'</w>',)
        pairs = get_pairs(word)
        if not pairs: return token+'</w>'
        while True:
            bigram = min(pairs, key=lambda pair: self.bpe_ranks.get(pair, float('inf')))
            if bigram not in self.bpe_ranks: break
            first, second = bigram
            new_word=[]; i=0
            while i < len(word):
                try:
                    j = word.index(first, i)
                    new_word.extend(word[i:j]); i=j
                except ValueError:
                    new_word.extend(word[i:]); break
                if word[i]==first and i < len(word)-1 and word[i+1]==second:
                    new_word.append(first+second); i+=2
                else:
                    new_word.append(word[i]); i+=1
            word = tuple(new_word)
            if len(word)==1: break
            else: pairs = get_pairs(word)
        word=' '.join(word)
        self.cache[token]=word
        return word

    def encode(self, text: str):
        bpe_tokens=[]
        text = text.lower().strip()
        for token in re_mod.findall(self.pat, text):
            token = ''.join(self.byte_encoder[b] for b in token.encode('utf-8'))
            bpe_tokens.extend(self.encoder[bpe_token] for bpe_token in self.bpe(token).split(' '))
        return bpe_tokens

    def tokenize(self, texts, context_length=77):
        sot = self.encoder['<|startoftext|>']
        eot = self.encoder['<|endoftext|>']
        all_tokens = []
        for text in texts:
            tokens = [sot] + self.encode(text)[:context_length-2] + [eot]
            # pad with eot? for CLIP tokenizer pad_token == eot
            padded = tokens + [eot] * (context_length - len(tokens))
            all_tokens.append(padded[:context_length])
        return torch.tensor(all_tokens, dtype=torch.long)

def pil_preprocess(image: Image.Image, size=224):
    # CLIP: resize shortest side to size, bicubic, center crop, normalize
    w, h = image.size
    if w < h:
        new_w = size
        new_h = int(h * size / w)
    else:
        new_h = size
        new_w = int(w * size / h)
    # PIL BICUBIC
    img = image.resize((new_w, new_h), resample=Image.BICUBIC)
    left = (new_w - size) // 2
    top = (new_h - size) // 2
    img = img.crop((left, top, left + size, top + size))
    arr = np.array(img).astype(np.float32) / 255.0
    mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
    std = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
    arr = (arr - mean) / std
    arr = np.transpose(arr, (2, 0, 1))  # CHW
    return torch.from_numpy(arr).unsqueeze(0)


def load_geo_location_encoder():
    # import location_encoder without triggering geoclip __init__ (which imports transformers)
    # load modules directly
    import types
    pkg = types.ModuleType('geoclip'); pkg.__path__=[str(GEOCLIP_DIR/'geoclip')]
    model_pkg = types.ModuleType('geoclip.model'); model_pkg.__path__=[str(GEOCLIP_DIR/'geoclip/model')]
    sys.modules['geoclip']=pkg; sys.modules['geoclip.model']=model_pkg
    # misc
    spec = importlib.util.spec_from_file_location('geoclip.model.misc', GEOCLIP_DIR/'geoclip/model/misc.py')
    misc = importlib.util.module_from_spec(spec); sys.modules['geoclip.model.misc']=misc; spec.loader.exec_module(misc)
    # rff
    rff_pkg = types.ModuleType('geoclip.model.rff'); rff_pkg.__path__=[str(GEOCLIP_DIR/'geoclip/model/rff')]
    sys.modules['geoclip.model.rff']=rff_pkg
    for name in ['functional','layers']:
        spec = importlib.util.spec_from_file_location(f'geoclip.model.rff.{name}', GEOCLIP_DIR/f'geoclip/model/rff/{name}.py')
        mod = importlib.util.module_from_spec(spec); sys.modules[f'geoclip.model.rff.{name}']=mod; spec.loader.exec_module(mod)
    # expose in rff pkg
    rff_pkg.functional = sys.modules['geoclip.model.rff.functional']
    rff_pkg.layers = sys.modules['geoclip.model.rff.layers']
    rff_pkg.GaussianEncoding = rff_pkg.layers.GaussianEncoding
    spec = importlib.util.spec_from_file_location('geoclip.model.location_encoder', GEOCLIP_DIR/'geoclip/model/location_encoder.py')
    le = importlib.util.module_from_spec(spec); sys.modules['geoclip.model.location_encoder']=le; spec.loader.exec_module(le)
    return le.LocationEncoder


def save_tensor(name, t):
    path = GOLDEN / f"{name}.npy"
    np.save(path, t.detach().cpu().numpy())
    print('  wrote', path.name, t.shape, t.dtype)


def main():
    GOLDEN.mkdir(parents=True, exist_ok=True)
    sd = load_safetensors(CLIP_DIR / 'model.safetensors')
    print('loaded safetensors keys:', len(sd))

    # tokenizer
    tok = SimpleCLIPTokenizer(CLIP_DIR/'vocab.json', CLIP_DIR/'merges.txt')

    # models
    vision = CLIPVision(sd).eval()
    text = CLIPText(sd).eval()
    logit_scale = sd['logit_scale'].clone()
    print('logit_scale', logit_scale.item())

    # text embeddings
    input_ids = tok.tokenize(TEXT_PROMPTS, 77)
    save_tensor('text_input_ids', input_ids)
    with torch.no_grad():
        text_emb = text(input_ids)
        text_emb_n = F.normalize(text_emb, dim=-1)
    save_tensor('text_embeddings', text_emb)
    save_tensor('text_embeddings_norm', text_emb_n)

    # vision per image
    image_embs = {}
    for name, path in IMAGES:
        if not os.path.exists(path):
            print('MISSING', path); continue
        img = Image.open(path).convert('RGB')
        px = pil_preprocess(img, 224)
        save_tensor(f'{name}_preprocessed', px)
        with torch.no_grad():
            emb, caps = vision(px, capture_blocks=(0,11,23))
        save_tensor(f'{name}_image_embedding', emb)
        for k,v in caps.items():
            save_tensor(f'{name}_vision_{k}', v)
        image_embs[name]=emb
        print(' ', name, 'embed norm', emb.norm().item())

    # logit scale / similarity sanity (first image vs texts)
    first = list(image_embs.keys())[0]
    with torch.no_grad():
        img_n = F.normalize(image_embs[first], dim=-1)
        logits = logit_scale.exp() * (img_n @ text_emb_n.t())
        probs = logits.softmax(dim=-1)
    save_tensor('kauai_text_logits', logits)
    save_tensor('kauai_text_probs', probs)

    # GeoCLIP location encoder
    LocationEncoder = load_geo_location_encoder()
    locenc = LocationEncoder(from_pretrained=False)
    state = torch.load(GEOCLIP_DIR/'geoclip/model/weights/location_encoder_weights.pth', map_location='cpu', weights_only=True)
    locenc.load_state_dict(state)
    locenc.eval()

    # gallery
    import pandas as pd
    gps = pd.read_csv(GEOCLIP_DIR/'geoclip/model/gps_gallery/coordinates_100K.csv')
    gallery = torch.tensor(gps[['LAT','LON']].values, dtype=torch.float32)
    save_tensor('gallery_coords_first1000', gallery[:1000])
    with torch.no_grad():
        loc_feats_1000 = locenc(gallery[:1000])
        loc_feats_1000_n = F.normalize(loc_feats_1000, dim=-1)
    save_tensor('location_features_1000', loc_feats_1000)
    save_tensor('location_features_1000_norm', loc_feats_1000_n)

    # full gallery features (for top-k reference) - compute in chunks
    print('encoding full gallery (100k)...')
    feats = []
    with torch.no_grad():
        for i in range(0, len(gallery), 4096):
            f = locenc(gallery[i:i+4096])
            feats.append(F.normalize(f, dim=-1))
    gallery_feats = torch.cat(feats, dim=0)
    save_tensor('gallery_features_norm', gallery_feats)

    # image encoder MLP and logit scale
    mlp_state = torch.load(GEOCLIP_DIR/'geoclip/model/weights/image_encoder_mlp_weights.pth', map_location='cpu', weights_only=True)
    logit_scale_geo = torch.load(GEOCLIP_DIR/'geoclip/model/weights/logit_scale_weights.pth', map_location='cpu', weights_only=True)
    # build mlp
    mlp = torch.nn.Sequential(torch.nn.Linear(768,768), torch.nn.ReLU(), torch.nn.Linear(768,512))
    mlp.load_state_dict(mlp_state); mlp.eval()
    # GeoCLIP uses CLIP image features (projected 768) -> mlp -> normalize
    # Use Kauai and the 3 RSDATA images
    results = {}
    with torch.no_grad():
        for name, emb in image_embs.items():
            img_feat = mlp(emb)
            img_feat_n = F.normalize(img_feat, dim=-1)
            save_tensor(f'{name}_geoclip_image_feat', img_feat)
            save_tensor(f'{name}_geoclip_image_feat_norm', img_feat_n)
            logits = logit_scale_geo.exp() * (img_feat_n @ gallery_feats.t())
            probs = logits.softmax(dim=-1)
            topv, topi = torch.topk(probs, 5, dim=1)
            top_gps = gallery[topi[0]].numpy().tolist()
            top_p = topv[0].numpy().tolist()
            results[name] = {'top5_gps': top_gps, 'top5_prob': top_p, 'top5_idx': topi[0].numpy().tolist()}
            print(' ', name, 'top5:', list(zip(top_gps, top_p)))
    # also save logit scales
    meta = {
        'clip_logit_scale': float(logit_scale.item()),
        'geoclip_logit_scale': float(logit_scale_geo.item()) if logit_scale_geo.ndim==0 else float(logit_scale_geo.reshape(-1)[0].item()),
        'images': [n for n,_ in IMAGES],
        'text_prompts': TEXT_PROMPTS,
        'geoclip_top5': results,
        'gallery_size': int(len(gallery)),
    }
    (GOLDEN/'meta.json').write_text(json.dumps(meta, indent=2))
    print('wrote meta.json')

if __name__ == '__main__':
    main()
