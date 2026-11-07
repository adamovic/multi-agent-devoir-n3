import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from embeddings.clip_encoder import CLIPEncoder

def test_clip_embeddings():
    encoder = CLIPEncoder()

    # Test encodage texte
    texts = ["Transformer architecture", "Scaled dot-product attention"]
    emb_text = encoder.encode_text(texts)
    assert emb_text.shape == (2, 512)

    # Test normalisation L2
    norms = np.linalg.norm(emb_text, axis=1)
    for n in norms:
        assert np.isclose(n, 1.0, atol=1e-3), f"Norme L2 incorrecte : {n}"

    print("test_clip_embeddings: PASSED")

if __name__ == "__main__":
    test_clip_embeddings()
