from fastapi import FastAPI
from pydantic import BaseModel
from document_loader import RAGPipeline

app = FastAPI()

class Query(BaseModel):
    question: str

@app.post("/ask")
def ask(query: Query):
    answer = RAGPipeline.query_rag(query.question)
    return {"answer": answer}

@app.get("/")
def read_root():
    return {"status": "Server is running"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
