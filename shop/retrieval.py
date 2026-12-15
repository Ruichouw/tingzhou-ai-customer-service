"""Policy retrieval. No external API required for the local lexical baseline."""

import hashlib
import os
import re
from collections import Counter
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from pymilvus import MilvusClient


def grams(text):
    return " ".join(
        dict.fromkeys(
            w[i : i + 2]
            for w in re.findall("[一-龥]+", text)
            for i in range(len(w) - 1)
        )
    )


class LocalFeatures(Embeddings):
    def embed_query(self, text):
        vector = [0.0] * 2048
        for word in grams(text).split():
            index = int.from_bytes(
                hashlib.blake2b(word.encode(), digest_size=4).digest(), "big"
            ) % len(vector)
            vector[index] += 1
        return vector

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]


class PolicyIndex:
    def __init__(self, uri, policies):
        model = os.getenv("SHOP_EMBED_MODEL")
        self.encoder = (
            OpenAIEmbeddings(
                model=model,
                base_url=os.environ["SHOP_EMBED_URL"],
                api_key=os.environ["SHOP_EMBED_KEY"],
                check_embedding_ctx_length=False,
                max_retries=0,
                request_timeout=10,
            )
            if model
            else LocalFeatures()
        )
        self.semantic = bool(model)
        self.texts = {code: body for code, _, body in policies}
        features = self.encoder.embed_documents(
            [terms + " " + body for _, terms, body in policies]
        )
        signature = repr(
            (model, os.getenv("SHOP_EMBED_URL"), policies, len(features[0]))
        )
        self.name = "tingzhou_" + hashlib.sha256(signature.encode()).hexdigest()[:16]
        self.client = MilvusClient(uri=uri, token=os.getenv("SHOP_MILVUS_TOKEN", ""))
        if not self.client.has_collection(self.name):
            self.client.create_collection(
                self.name,
                dimension=len(features[0]),
                metric_type="COSINE",
                id_type="string",
                max_length=32,
                consistency_level="Strong",
            )
        self.client.upsert(
            self.name, [dict(id=k, vector=v) for k, v in zip(self.texts, features)]
        )
        self.client.load_collection(self.name)

    def nearest(self, text):
        vector = self.encoder.embed_query(text)
        if not any(vector):
            return []
        hits = self.client.search(
            self.name, data=[vector], limit=3, consistency_level="Strong"
        )[0]
        return [
            hit["id"]
            for hit in hits
            if hit["distance"] > (0.45 if self.semantic else 0.05)
        ]

    def search(self, db, text):
        query = " OR ".join(grams(text).split())
        lexical = (
            db.execute(
                "SELECT code FROM docs WHERE docs MATCH ? ORDER BY bm25(docs,0,1,0,5) LIMIT 3",
                (query,),
            ).fetchall()
            if query
            else []
        )
        scores = Counter()
        for weight, ranking in [
            (1.2, [r[0] for r in lexical]),
            (1, self.nearest(text)),
        ]:
            for rank, code in enumerate(ranking, 1):
                scores[code] += weight / (60 + rank)
        return [(k, self.texts[k]) for k, _ in scores.most_common(2)]
