import torch
from sentence_transformers import SentenceTransformer

embedder = SentenceTransformer("mixedbread-ai/mxbai-embed-xsmall-v1",
                               device="cpu",
                               model_kwargs={"dtype": torch.float32})