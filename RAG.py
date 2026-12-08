from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import tiktoken
from langchain_huggingface import HuggingFaceEmbeddings
import dotenv
from langchain_chroma import Chroma
import hashlib
import os
from openai import OpenAI
import time

dotenv.load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")

client = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=groq_api_key)

model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    encode_kwargs={"normalize_embeddings": True},
)


def llm(query, context):
    system_prompt = f""" You are the medical information assistant. You are given a set of documents and a question.
    You need to provide an answer based on the context provided in the documents. If the answer is not present in the documents, 
    you should respond with "I don't have enough information to answer this question.". 
    Please do not make up answers or provide information that is not supported by the documents. Cite the source using [Source N] notation
    if te sources contradict each other, provide the the contradictory information.Be concise and provide the answer in a clear and understandable manner.
    You should not provide any information that is not present in the documents.
    Never speculate or provide information that is not supported by the documents.
    Sources : {context} """

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query},
    ]

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=messages,
        temperature=0.3,
        max_completion_tokens=500,
    )
    return response.choices[0].message.content


vectorstore = Chroma(
    persist_directory="D:\\ai_engineering\\vectorstore",
    embedding_function=model,
    collection_name="symptoms",
    collection_metadata={"hnsw:space": "cosine"},
)


def generate_id(docs):
    # Generate unique IDs for the documents based on their content
    return [hashlib.md5(doc.page_content.encode("utf-8")).hexdigest() for doc in docs]


# Reading PDF file
def read_pdf(file_path) -> list[Document]:
    docs = []
    pdf = PdfReader(file_path)

    for i, page in enumerate(pdf.pages):
        doc = Document(
            page_content=page.extract_text() or "",
            metadata={"source": f"{file_path} - page {i + 1}"},
        )
        docs.append(doc)

    return docs


def main():
    docs = read_pdf("D:\\ai_engineering\\symptoms.pdf")

    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=120, chunk_overlap=20, encoding_name="cl100k_base"
    )

    chunks = splitter.split_documents(docs)

    ids = generate_id(chunks)
    print(f"Generated {len(ids)} unique IDs for the chunks.")
    print(f"First 5 IDs: {ids[:5]}")

    # Store chunks and generate embeddings
    vectorstore.add_documents(chunks, ids=ids)

    while True:
        input_text_from_user = input("Enter your message: ").strip().lower()
        # Exit condition
        if input_text_from_user.lower() == "bye":
            print("Exiting the chatbot. Goodbye!")
            break

        # Empty input validation
        if not input_text_from_user:
            print("Please enter a message.")
            continue
        retrieved_chunks = vectorstore.similarity_search_with_score(
            input_text_from_user, k=3
        )
        print("Retrieved relevant documents based on your query.")
        retrieved_chunks = vectorstore.similarity_search_with_score(
            input_text_from_user, k=3
        )

        print("\nRetrieved relevant documents:")

        parts = []
        for i, (doc, score) in enumerate(retrieved_chunks):
            print(f"Document {i + 1} (Score: {score}):")
            print(doc.page_content)
            print("-" * 80)
            parts.append(f"[Source {i + 1}]: {doc.page_content}")

        context = "\n\n---------\n\n".join(parts)
        answers = llm(input_text_from_user, context)
        print("\nAnswer from the model:")
        # using time.sleep to simulate streaming of the answer
        for char in answers:
            print(char, end="", flush=True)
            time.sleep(0.5)


if __name__ == "__main__":
    main()
