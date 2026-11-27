import os

from dotenv import load_dotenv
from langchain_community.embeddings import ZhipuAIEmbeddings
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

# Zhipu embedding-3 supports 256 / 512 / 1024 / 2048.
# OpenAI text-embedding-3-small is 1536 and stays in the separate langchain-docs index.
ZHIPU_MODEL = "embedding-3"
ZHIPU_DIMENSION = 1024
INDEX_NAME = "langchain-docs-zhipu"


def zhipu_embeddings() -> ZhipuAIEmbeddings:
    # ZhipuAIEmbeddings reads ZHIPUAI_API_KEY. This project stores ZHIPU_API_KEY.
    return ZhipuAIEmbeddings(
        model=ZHIPU_MODEL,
        dimensions=ZHIPU_DIMENSION,
        api_key=os.environ["ZHIPU_API_KEY"],
    )


if __name__ == "__main__":
    vector = zhipu_embeddings().embed_query("langchain documentation")
    print(f"Zhipu {ZHIPU_MODEL} dimension: {len(vector)}")
    if len(vector) != ZHIPU_DIMENSION:
        raise SystemExit(
            f"expected {ZHIPU_DIMENSION} dimensions, got {len(vector)}"
        )

    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

    if pc.has_index(INDEX_NAME):
        print(f"Index '{INDEX_NAME}' found, deleting...")
        pc.delete_index(INDEX_NAME)

    pc.create_index(
        name=INDEX_NAME,
        vector_type="dense",
        dimension=ZHIPU_DIMENSION,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
    print(f"Index '{INDEX_NAME}' created")
    print(pc.describe_index(INDEX_NAME))
