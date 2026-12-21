/* SPDX-License-Identifier: Unlicense
 * registry.c — the pinned artifact table for every model file, and the
 * on-disk verifier. Generated from $HOME/models/clipcl-manifest.json on
 * 2026-12-21; all URLs verified live the same day (GeoCLIP from the
 * geo-clip repo at commit 38cf5e3, CLIP and StreetCLIP from HuggingFace).
 * StreetCLIP is CC BY-NC 4.0: optional, never required, never
 * redistributed.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <stdio.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>

#include "registry.h"
#include "sha256.h"

#define CLIPCL_REGISTRY_N 24

static const clipcl_registry_entry clipcl_registry[CLIPCL_REGISTRY_N] = {
    /* geoclip (MIT): heads + 100k GPS gallery, from the geo-clip repo. */
    { "geoclip", "geoclip/image_encoder_mlp_weights.pth", 3938907,
      "5342c391eec961796d04d02f2bd670bfa97b34ce32c656d0e0676581103c2c14",
      "https://raw.githubusercontent.com/VicenteVivan/geo-clip/38cf5e389eaae9d95b0bb6b9ce20217d1f1aa998/geoclip/model/weights/image_encoder_mlp_weights.pth", 0 },
    { "geoclip", "geoclip/location_encoder_weights.pth", 37806041,
      "94b80ae3af89fca78539e129dd2929d321247f5ceeeb0a31bc2c31041a253394",
      "https://raw.githubusercontent.com/VicenteVivan/geo-clip/38cf5e389eaae9d95b0bb6b9ce20217d1f1aa998/geoclip/model/weights/location_encoder_weights.pth", 0 },
    { "geoclip", "geoclip/logit_scale_weights.pth", 759,
      "9568e2e09dd19083082bf285b2c0c126867e40dbd275a8ee8c621888b861904e",
      "https://raw.githubusercontent.com/VicenteVivan/geo-clip/38cf5e389eaae9d95b0bb6b9ce20217d1f1aa998/geoclip/model/weights/logit_scale_weights.pth", 0 },
    { "geoclip", "geoclip/coordinates_100K.csv", 2024065,
      "3a00b1ba58f13443db726533b6399b39609e292df09d4e58792fa5949d1838b1",
      "https://raw.githubusercontent.com/VicenteVivan/geo-clip/38cf5e389eaae9d95b0bb6b9ce20217d1f1aa998/geoclip/model/gps_gallery/coordinates_100K.csv", 0 },
    /* clip-vit-large-patch14 (MIT): the CLIP backbone + tokenizer. */
    { "clip", "geoclip/clip-vit-large-patch14/model.safetensors", 1710540580,
      "a2bf730a0c7debf160f7a6b50b3aaf3703e7e88ac73de7a314903141db026dcb",
      "https://huggingface.co/openai/clip-vit-large-patch14/resolve/main/model.safetensors", 0 },
    { "clip", "geoclip/clip-vit-large-patch14/config.json", 4519,
      "8a09b467700c58138c29d53c605b34ebc69beaadd13274a8a2af8ad2c2f4032a",
      "https://huggingface.co/openai/clip-vit-large-patch14/resolve/main/config.json", 0 },
    { "clip", "geoclip/clip-vit-large-patch14/vocab.json", 961143,
      "3f0c4f7d2086b61b38487075278ea9ed04edb53a03cbb045b86c27190fa8fb69",
      "https://huggingface.co/openai/clip-vit-large-patch14/resolve/main/vocab.json", 0 },
    { "clip", "geoclip/clip-vit-large-patch14/merges.txt", 524619,
      "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a",
      "https://huggingface.co/openai/clip-vit-large-patch14/resolve/main/merges.txt", 0 },
    { "clip", "geoclip/clip-vit-large-patch14/preprocessor_config.json", 316,
      "910e70b3956ac9879ebc90b22fb3bc8a75b6a0677814500101a4c072bd7857bd",
      "https://huggingface.co/openai/clip-vit-large-patch14/resolve/main/preprocessor_config.json", 0 },
    { "clip", "geoclip/clip-vit-large-patch14/tokenizer.json", 2224003,
      "a83e0809aa4c3af7208b2df632a7a69668c6d48775b3c3fe4e1b1199d1f8b8f4",
      "https://huggingface.co/openai/clip-vit-large-patch14/resolve/main/tokenizer.json", 0 },
    { "clip", "geoclip/clip-vit-large-patch14/tokenizer_config.json", 905,
      "deef455e52fa5e8151e339add0582e4235f066009601360999d3a9cda83b1129",
      "https://huggingface.co/openai/clip-vit-large-patch14/resolve/main/tokenizer_config.json", 0 },
    { "clip", "geoclip/clip-vit-large-patch14/special_tokens_map.json", 389,
      "f8c0d6c39aee3f8431078ef6646567b0aba7f2246e9c54b8b99d55c22b707cbf",
      "https://huggingface.co/openai/clip-vit-large-patch14/resolve/main/special_tokens_map.json", 0 },
    { "clip", "geoclip/clip-vit-large-patch14/README.md", 7947,
      "de4274ec48590ab3aa1c239720ff55e99a37f4165c117ba3ad7af2b7df72687c",
      "https://huggingface.co/openai/clip-vit-large-patch14/resolve/main/README.md", 0 },
    /* streetclip (CC BY-NC 4.0): optional, never required. */
    { "streetclip", "streetclip/pytorch_model.bin", 1711981793,
      "cf6dc3802a8bf9301560b1aa0cd1fa983b4139f96a1befc43802e387401fe6c0",
      "https://huggingface.co/geolocal/StreetCLIP/resolve/main/pytorch_model.bin", 1 },
    { "streetclip", "streetclip/config.json", 4947,
      "87df4b0f5aa5567c637b3403bb9c53e07427070874fd6fe816a0eed2fb0144e1",
      "https://huggingface.co/geolocal/StreetCLIP/resolve/main/config.json", 1 },
    { "streetclip", "streetclip/merges.txt", 524657,
      "f526393189112391ce6f9795d4695f704121ce452c3aad1f5335cc41337eba85",
      "https://huggingface.co/geolocal/StreetCLIP/resolve/main/merges.txt", 1 },
    { "streetclip", "streetclip/vocab.json", 862328,
      "5047b556ce86ccaf6aa22b3ffccfc52d391ea4accdab9c2f2407da5b742d4363",
      "https://huggingface.co/geolocal/StreetCLIP/resolve/main/vocab.json", 1 },
    { "streetclip", "streetclip/preprocessor_config.json", 380,
      "da9f43b1a0d67c29629316528ae2c09275fc530fc7cbbd51ba90c51e2cf5e81a",
      "https://huggingface.co/geolocal/StreetCLIP/resolve/main/preprocessor_config.json", 1 },
    { "streetclip", "streetclip/tokenizer.json", 2224091,
      "c0d6af4449ae8bc25ea4717c8b77c4c83bc03408e7038fa3ae192860df915c61",
      "https://huggingface.co/geolocal/StreetCLIP/resolve/main/tokenizer.json", 1 },
    { "streetclip", "streetclip/tokenizer_config.json", 996,
      "6db74c5f23d89ff22021384cc5443b03fa2e1edbd09d8e82f84353b92ae808e1",
      "https://huggingface.co/geolocal/StreetCLIP/resolve/main/tokenizer_config.json", 1 },
    { "streetclip", "streetclip/special_tokens_map.json", 472,
      "c4864a9376a8401918425bed71fc14fc0e81f9b59ec45c1cf96cccb2df508eac",
      "https://huggingface.co/geolocal/StreetCLIP/resolve/main/special_tokens_map.json", 1 },
    { "streetclip", "streetclip/README.md", 8860,
      "ef7dd669fe72e04bb1eb9e7c67ff69d4c0e3cc7521dde680ff59dcc50c9d636f",
      "https://huggingface.co/geolocal/StreetCLIP/resolve/main/README.md", 1 },
    { "streetclip", "streetclip/nagasaki.jpg", 888904,
      "0131f238f57aec674386e2466298d23d9ebd7c47c7dbd4c6dedc0293a1ada608",
      "https://huggingface.co/geolocal/StreetCLIP/resolve/main/nagasaki.jpg", 1 },
    { "streetclip", "streetclip/sanfrancisco.jpeg", 590856,
      "840d187736b86db88fceaeabf9ae948916f80080837edbcc72c9a6b5f5e86ce9",
      "https://huggingface.co/geolocal/StreetCLIP/resolve/main/sanfrancisco.jpeg", 1 },
};

int clipcl_registry_count(void)
{
    return CLIPCL_REGISTRY_N;
}

const clipcl_registry_entry *clipcl_registry_get(int i)
{
    return (i >= 0 && i < CLIPCL_REGISTRY_N) ? &clipcl_registry[i] : NULL;
}

const clipcl_registry_entry *clipcl_registry_find(const char *path)
{
    int i;

    if (!path)
        return NULL;
    for (i = 0; i < CLIPCL_REGISTRY_N; i++)
        if (strcmp(clipcl_registry[i].path, path) == 0)
            return &clipcl_registry[i];
    return NULL;
}

int clipcl_registry_verify(const char *root, int *n_present, int *n_missing,
                           char *err, size_t errsz)
{
    char path[4096], hex[65];
    struct stat st;
    int i, present = 0, missing = 0;

    if (!root) {
        if (err && errsz)
            snprintf(err, errsz, "no models root given");
        return -1;
    }
    for (i = 0; i < CLIPCL_REGISTRY_N; i++) {
        const clipcl_registry_entry *e = &clipcl_registry[i];

        snprintf(path, sizeof path, "%s/%s", root, e->path);
        if (stat(path, &st) != 0 || !S_ISREG(st.st_mode)) {
            missing++;
            continue;
        }
        if ((long long)st.st_size != e->bytes) {
            if (err && errsz)
                snprintf(err, errsz, "<%s> is %lld bytes, pinned %lld", path,
                         (long long)st.st_size, e->bytes);
            return -1;
        }
        if (clipcl_sha256_file(path, hex, err, errsz) != 0)
            return -1;
        if (strcasecmp(hex, e->sha256) != 0) {
            if (err && errsz)
                snprintf(err, errsz, "<%s> sha256 is %s, pinned %s", path,
                         hex, e->sha256);
            return -1;
        }
        present++;
    }
    if (n_present)
        *n_present = present;
    if (n_missing)
        *n_missing = missing;
    return 0;
}