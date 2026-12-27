
from pathlib import Path
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

def split_into_chunks(text, chunk_size=100, overlap=20):
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Overlap must be >= 0 and smaller than chunk_size")

    words = text.split()
    chunks = []

    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk = words[start:end]

        chunks.append(" ".join(chunk))

        start += chunk_size - overlap

    return chunks


def ingest_pages(pages):
    knowledge_base = []

    for page in pages:
        chunks = split_into_chunks(
            page["content"],
            chunk_size=100,
            overlap=20
        )

        for chunk in chunks:
            knowledge_base.append({
                "page_number": page["page_number"],
                "content": chunk
            })

    documents = [
        item["content"] for item in knowledge_base
    ]

    embeddings = model.encode(documents)

    for index, item in enumerate(knowledge_base):
        item["embedding"] = embeddings[index]

    return knowledge_base





def semantic_search(knowledge_base, query, threshold=0.40):
    query_embedding = model.encode([query])

    document_embeddings = [
        item["embedding"] for item in knowledge_base
    ]

    scores = cosine_similarity(
        query_embedding,
        document_embeddings
    ).flatten()

    results = []

    for index, score in enumerate(scores):
        if score >= threshold:
            results.append({
                "page_number": knowledge_base[index]["page_number"],
                "content": knowledge_base[index]["content"],
                "score": round(float(score), 4)
            })

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return results





def read_pdf(file_path):

    pdf_path = Path(file_path)

    if not pdf_path.exists():
        raise FileNotFoundError("PDF file not found")

    reader = PdfReader(pdf_path)

    extracted_pages = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text() or ""

        extracted_pages.append({
            "page_number": page_number,
            "content": text
        })

    return extracted_pages


def search_pages(pages, keyword):

    matching_pages = []

    for page in pages:

        if keyword.lower() in page["content"].lower():

            matching_pages.append(page)

    return matching_pages


def rank_pages(pages, query):

    ranked_pages = []

    query_lower = query.lower()
    query_words = query_lower.split()

    for page in pages:

        content = page["content"].lower()

        score = 0

        # Exact phrase match
        if query_lower in content:
            score += 10

        # Individual word frequency
        for word in query_words:
            score += content.count(word)

        # Both query words present
        if all(word in content for word in query_words):
            score += 5

        if score > 0:
            ranked_pages.append({
                "page_number": page["page_number"],
                "content": page["content"],
                "score": score
            })

    ranked_pages.sort(
        key=lambda page: page["score"],
        reverse=True
    )

    return ranked_pages


def search_pages_tfidf(pages, query):

    # Extract page contents to create our document collection
    documents = [page["content"] for page in pages]

    # Create TF-IDF vectorizer
    vectorizer = TfidfVectorizer()

    # Convert all pages into TF-IDF vectors
    tfidf_matrix = vectorizer.fit_transform(documents)

    # Convert the user's query into a TF-IDF vector
    query_vector = vectorizer.transform([query])

    # Calculate similarity between query and every page
    similarities = cosine_similarity(
        query_vector,
        tfidf_matrix
    ).flatten()

    ranked_pages = []

    for index, score in enumerate(similarities):

        if score > 0:
            ranked_pages.append({
                "page_number": pages[index]["page_number"],
                "content": pages[index]["content"],
                "score": round(float(score), 4)
            })

    # Highest similarity first
    ranked_pages.sort(
        key=lambda page: page["score"],
        reverse=True
    )

    return ranked_pages



if __name__ == "__main__":
    pages = read_pdf("documents/sample1.pdf")

    knowledge_base = ingest_pages(pages)

    print(f"Indexed {len(knowledge_base)} pages.")

    query = input("\nAsk an engineering question: ")

    results = semantic_search(knowledge_base, query)

    if not results:
        print("\nI couldn't find sufficiently relevant information "
            "in the uploaded document.")
    else:
        for result in results[:3]:
            print(f"\nPage: {result['page_number']}")
            print(f"Similarity: {result['score']}")
            print(result["content"][:500])