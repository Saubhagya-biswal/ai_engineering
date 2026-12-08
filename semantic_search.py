
import dotenv
from sentence_transformers import SentenceTransformer, util

dotenv.load_dotenv()

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def main():
    sentences = [
        "That is a happy person",
        "That is a happy dog",
        "That is a very happy person",
        "Today is a sunny day"
    ]

    query = "I am feeling happy today"

    # Generate embeddings for sentences
    embeddings = model.encode(sentences)

    # Generate embedding for query
    query_embeddings = model.encode([query])

    # Perform semantic search
    results = util.semantic_search(
        query_embeddings,
        embeddings,
        top_k=2
    )

    # Display results
    for result in results[0]:
        print(f"Sentence: {sentences[result['corpus_id']]}")
        print(f"Similarity Score: {result['score']:.4f}")
        print("-" * 50)


if __name__ == "__main__":
    main()
