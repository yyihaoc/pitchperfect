import os
import asyncio
from pinecone import Pinecone
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain.text_splitter import RecursiveCharacterTextSplitter
from crawl4ai import AsyncWebCrawler, CrawlerRunConfig, BrowserConfig, CacheMode
from crawl4ai.processors.pdf import PDFCrawlerStrategy, PDFContentScrapingStrategy

if "PINECONE_API_KEY" not in os.environ:
    raise ValueError("PINECONE_API_KEY environment variable not set.")

INDEX_NAME_VC = "nst2046-pitch-perfect-vc"
INDEX_NAME_SOCIAL_IMPACT = "nst2046-pitch-perfect-social-impact"
INDEX_NAME_ACCELERATOR = "nst2046-pitch-perfect-accelerator"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=2000,
    chunk_overlap=150,
    length_function=len,
)

# Add the URLs you wish to scrape here
site_records = [
    # For venture capital
    {"url": "https://www.ycombinator.com/library/4A-a-guide-to-seed-fundraising", "source": "YCombinator", "type": "vc"},
    {"url": "https://www.ycombinator.com/library/Gh-yc-guide-to-business-models", "source": "YCombinator", "type": "vc"},
    {"url": "https://www.av.vc/blog/mastering-seed-stage-investing-a-playbook-for-success", "source": "Alumni Ventures", "type": "vc"},
    {"url": "https://tyastunggal.com/p/7-powers-the-foundations-of-business", "source": "7 Powers: The Foundations of Business Strategy by Hamilton Helmer", "type": "vc"},
    {"url": "https://www.goingvc.com/post/how-investors-use-tam-sam-som-to-evaluate-startups", "source": "How Investors Use TAM, SAM, SOM to Evaluate Startups", "type": "vc"},

    # For social impact
    {"url": "https://www.undp.org/sustainable-development-goals", "source": "UNDP", "type": "social-impact"},
    {"url": "https://fairforceconsulting.medium.com/5-business-growth-strategies-for-social-impact-startups-80bbfc232af3", "source": "Medium", "type": "social-impact"},
    {"url": "https://hbr.org/2020/09/social-impact-efforts-that-create-real-value", "source": "HBR", "type": "social-impact"},
    {"url": "https://marcuseaston.medium.com/the-rise-of-social-impact-startups-how-businesses-in-2025-are-changing-the-world-for-good-59c5516def89", "source": "Medium", "type": "social-impact"},
    {"url": "https://thesuccessfulfounder.com/the-role-of-social-impact-in-modern-startups", "source": "The Successful Founder", "type": "social-impact"},
    {"url": "https://medium.com/we-are-human/how-can-startups-have-a-genuinely-positive-influence-on-society-ed09a713ef5c", "source": "Medium", "type": "social-impact"},

    # For accelerator
    {"url": "https://www.acceleratorapp.co/en/blogs/category/ecosystem/blog/how-to-evaluate-high-potential-startups", "source": "Accelerator App", "type": "accelerator"},
    {"url": "https://fastercapital.com/topics/what-are-the-selection-criteria-for-a-startup-accelerator-program.html", "source": "fastercapital", "type": "accelerator"},
    {"url": "https://www.acterio.com/resources/streamline-the-startup-application-process", "source": "acterio", "type": "accelerator"},
    {"url": "https://www.paulgraham.com/founders.html", "source": "Paul Graham", "type": "accelerator"},
]

# Add the PDFs you wish to scrape here, highly dependent on pdf quality
pdf_records = [
]

browser_config = BrowserConfig(headless=True, verbose=False)
site_crawl_config = CrawlerRunConfig(cache_mode=CacheMode.BYPASS)

# Initialize the PDF crawler strategy
pdf_crawler_strategy = PDFCrawlerStrategy()
pdf_crawl_config = CrawlerRunConfig(scraping_strategy=PDFContentScrapingStrategy())

async def crawl_and_get_documents(crawler: AsyncWebCrawler, records: list[dict], type: str) -> list[Document]:
    """Crawls URLs and converts the fetched content into LangChain Documents."""
    all_chunks = []
    config = site_crawl_config if type == "site" else pdf_crawl_config
    print(f"--- Starting crawl for {len(records)} URLs ---")
    tasks = []
    for record in records:
        tasks.append(crawler.arun(url=record["url"], config=config))

    results = await asyncio.gather(*tasks, return_exceptions=True)

    print("--- Completed crawl. Processing results... ---")
    for i, result in enumerate(results):
        record = records[i]
        if isinstance(result, Exception):
            print(f"Error crawling {record['url']}: {result}")
            continue
        if result and result.success and result.markdown:
            content = result.markdown.fit_markdown or result.markdown.raw_markdown
            if content:
                print(f"Successfully crawled: {record['url']} ({len(content)} chars). Splitting...")
                chunks = text_splitter.split_text(content)
                print(f"--- Split into {len(chunks)} chunks. ---")

                for chunk_content in chunks:
                    doc = Document(
                        page_content=chunk_content,
                        metadata={"source": record["source"], "url": record["url"], "type": record["type"]}
                    )
                    all_chunks.append(doc)
            else:
                print(f"Warning: No markdown content extracted from {record['url']}")
        else:
            status = result.status_code if result else 'N/A'
            print(f"Failed to crawl {record['url']}. Status: {status}")

    return all_chunks

async def upsert_docs_to_pinecone(index_name: str, documents: list[Document]):
    """Embeds LangChain Documents and upserts them to Pinecone."""
    if not documents:
        print("No documents to upsert.")
        return

    print(f"\n--- Processing Index: {index_name} ---")
    pc = Pinecone()

    index_list = pc.list_indexes()
    existing_index_names = [index.name for index in index_list]
    
    if index_name not in existing_index_names:
        print(f"Index '{index_name}' does not exist. Please create it first.")
        return

    print(f"Embedding {len(documents)} documents using '{EMBEDDING_MODEL}' and upserting to Pinecone...")
    try:
        embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        PineconeVectorStore.from_documents(
            documents,
            embeddings,
            index_name=index_name
        )
        print(f"Successfully upserted {len(documents)} documents to index '{index_name}'.")
    except Exception as e:
        print(f"Error during embedding or upserting: {e}")

def split_docs(docs: list[Document]):
    vc_docs, social_impact_docs, accelerator_docs = [], [] ,[]
    for doc in docs:
        doc_type = doc.metadata["type"]
        if doc_type == "vc":
            vc_docs.append(doc)
        elif doc_type == "social-impact":
            social_impact_docs.append(doc)
        else:
            accelerator_docs.append(doc)
    return vc_docs, social_impact_docs, accelerator_docs

# Just for peeking into how the chunks are separated
async def store_to_file(all_chunks: list[Document]):
    i = 0
    for chunk in all_chunks:
        with open(f"document_{i}", "w") as f:
            f.write(chunk.page_content)
        i += 1
    return

async def main():
    async with AsyncWebCrawler(config=browser_config) as crawler:
        site_documents_to_upsert = await crawl_and_get_documents(crawler, site_records, type="site")

    async with AsyncWebCrawler(crawler_strategy=pdf_crawler_strategy) as crawler:
        pdf_documents_to_upsert = await crawl_and_get_documents(crawler, pdf_records, type="pdf")

    await store_to_file(pdf_documents_to_upsert)

    documents_to_upsert = site_documents_to_upsert + pdf_documents_to_upsert

    vc_docs, social_impact_docs, accelerator_docs = split_docs(documents_to_upsert)

    await upsert_docs_to_pinecone(INDEX_NAME_VC, vc_docs)
    await upsert_docs_to_pinecone(INDEX_NAME_SOCIAL_IMPACT, social_impact_docs)
    await upsert_docs_to_pinecone(INDEX_NAME_ACCELERATOR, accelerator_docs)

    print("\n--- Crawl and upsert process complete. ---")

    # print("Storing in a file")
    # await store_to_file(documents_to_upsert)


if __name__ == "__main__":
    asyncio.run(main())