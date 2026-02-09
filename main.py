from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import rag_logic

app = FastAPI(title="Gemini RAG API")

class QuestionRequest(BaseModel):
    question: str

class IngestRequest(BaseModel):
    file_path: str
    topic: str

@app.post("/ingest")
def ingest_data(request: IngestRequest):
    result = rag_logic.ingest_pdf(request.file_path, request.topic)
    if "Error" in result:
        raise HTTPException(status_code=400, detail=result)
    return{"status":"success", "message":result}

@app.post("/query")
def query_rag(request: QuestionRequest):
    try:
        answer = rag_logic.query_rag(request.question)
        return {"answer": answer}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    import argparse
    parser = argparse.ArgumentParser(description="Run the Gemini RAG API")
    parser.add_argument("--port", type=int, default=8001, help="Port to run the server on")
    args = parser.parse_args()
    
    print(f"Starting server on port {args.port}...")
    uvicorn.run(app, host="0.0.0.0", port=args.port)
