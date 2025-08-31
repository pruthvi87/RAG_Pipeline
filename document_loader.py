from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain.document_loaders.pdf import PyPDFDirectoryLoader  # IGNORE
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.schema.document import Document
from langchain_community.embeddings.bedrock import BedrockEmbeddings
from langchain_aws import BedrockEmbeddings
from langchain.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from langchain.vectorstores.chroma import Chroma

CHROMA_PATH = "chroma"

PROMPT_TEMPLATE = """
Answer the question based only on the following context:

{context}

---

Answer the question based on the above context: {question}
"""

class RAGPipeline:
    @staticmethod
    def load_documents():
        loader = PyPDFDirectoryLoader("data")
        documents = loader.load()
        # print(f"Loaded {len(documents)} documents from the directory.")
        # print(documents[0])
        return documents

    @staticmethod
    def split_documents(documents: list[Document]):
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=800,
                                                       chunk_overlap=80,
                                                       length_function=len,
                                                       is_separator_regex=False)
        return text_splitter.split_documents(documents)

    def get_embedding_function():
        embeddings = BedrockEmbeddings(
            credentials_profile_name="default",
            model_id="amazon.titan-embed-text-v1",
            region_name="us-west-2",
        )
        return embeddings

    def add_to_chroma(chunks: list[Document]):
        db = Chroma(
            persist_directory=CHROMA_PATH,
            embedding_function=RAGPipeline.get_embedding_function()
        )

        chunk_with_ids = calculate_chunk_ids(chunks)

        existing_items = db.get(include=[])
        existing_ids = set(existing_items["ids"])

        new_chunks = []
        for chunk in chunk_with_ids:
            if chunk.metadata["id"] not in existing_ids:
                new_chunks.append(chunk)
        
        if len(new_chunks):
            new_chunk_ids = [chunk.metadata["id"] for chunk in new_chunks]
            print(f"Adding {len(new_chunks)} new chunks to the database.")
            db.add_documents(new_chunks, id=new_chunk_ids)
            db.persist()
        else:
            print("No new chunks to add to the database.")
    
    @staticmethod
    def calculate_chunk_ids(chunks: list[Document]):
        last_page_id = None
        current_chunk_index = 0

        for chunk in chunks:
            souce = chunk.metadata.get("source")
            page = chunk.metadata.get("page")
            current_page_id = f"{souce}:{page}"

            if current_page_id == last_page_id:
                current_chunk_index += 1
            else:
                current_chunk_index = 0

            chunk_id = f"{current_page_id}:{current_chunk_index}"
            last_page_id = current_page_id

            chunk.metadata["id"] = chunk_id

        return chunks
      
    @staticmethod
    def query_rag(text: str):
        embedding_function = RAGPipeline.get_embedding_function()
        db = Chroma(
            persist_directory=CHROMA_PATH,
            embedding_function=RAGPipeline.get_embedding_function()
        )
        results = db.similarity_search_with_score(text, k=5)
         
        context_text = "\n\n--- \n\n".join([doc.page_content for doc, _score in results])
        prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
        prompt = prompt_template.format(context=context_text, question=text)
         #print(prompt)
         
        model = ChatOpenAI(model="gpt-4o-mini", temperature=0.7, api_key="")
        response_text = model.invoke(prompt)
        print(response_text)
        return response_text
 
#documents = load_documents()
#splitDocs = split_documents(documents= documents)
#add_to_chroma(chunks=splitDocs)
#print(splitDocs[0])
#RAGPipeline.query_rag("What equipment is needed to play the game?")
RAGPipeline.query_rag("What equipment is needed to play the game?")
