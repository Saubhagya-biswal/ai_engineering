import dotenv
from sentence_transformers import SentenceTransformer

dotenv.load_dotenv()

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

def main():
    sentences = [
        "That is a happy person",
        "That is a happy dog",
        "That is a very happy person",
        "Today is a sunny day"
    ]
    embeddings = model.encode(sentences)
    print(embeddings)
    print(embeddings.shape)


if __name__ == "__main__":
    main()