# SPDX-License-Identifier: MIT
"""Embed one locally preprocessed RT-J graph with the pinned encoder."""

import argparse
import json
from pathlib import Path

ENCODER_NAME = "all-MiniLM-L12-v2"
ENCODER_REPO = f"sentence-transformers/{ENCODER_NAME}"
ENCODER_REVISION = "a50ef00143b4d5391434df20ae11632588ac25be"
ENCODER_DIM = 384


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--encoder", type=Path, help="local pinned encoder snapshot")
    args = parser.parse_args()

    import torch
    from rt.preprocess._preprocess import update_meta_with_embeddings
    from sentence_transformers import SentenceTransformer

    graph = args.graph
    texts = json.loads((graph / "text.json").read_bytes())
    print(f"Embedding {len(texts)} graph strings", flush=True)
    encoder = SentenceTransformer(
        str(args.encoder) if args.encoder else ENCODER_REPO,
        revision=None if args.encoder else ENCODER_REVISION,
        local_files_only=args.encoder is not None,
        device=args.device,
        model_kwargs={
            "dtype": (
                torch.bfloat16
                if torch.device(args.device).type == "cuda"
                else torch.float32
            )
        },
    )
    vectors = encoder.encode(
        texts,
        convert_to_tensor=True,
        convert_to_numpy=False,
        batch_size=args.batch_size,
        show_progress_bar=True,
    )
    if vectors.shape != (len(texts), ENCODER_DIM):
        raise RuntimeError(f"unexpected embedding shape {tuple(vectors.shape)}")
    path = graph / f"text_emb_{ENCODER_NAME}.bin"
    data = vectors.to(torch.bfloat16).cpu().view(torch.int16).numpy()
    with path.open("xb") as stream:
        data.tofile(stream)
    update_meta_with_embeddings(graph, ENCODER_NAME, ENCODER_DIM)
    print(f"Wrote {path}", flush=True)


if __name__ == "__main__":
    main()
