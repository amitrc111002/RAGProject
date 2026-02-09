import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_classic.chains import RetrievalQA

load_dotenv()

# Using confirmed available models
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
llm = ChatGoogleGenerativeAI(model="models/gemini-flash-latest", temperature=0.5)
persist_base_directory = "./vector_stores"

def ingest_pdf(file_path: str, topic: str):
    if not os.path.exists(file_path):
        return f"Error: File '{file_path}' not found."
    
    valid_topics = ["finance", "technology", "marketing"]
    if topic.lower() not in valid_topics:
        return f"Error: Invalid topic '{topic}'. Must be one of {valid_topics}."
        
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = text_splitter.split_documents(documents)
    
    topic_path = os.path.join(persist_base_directory, topic.lower())
    
    # Initialize Chroma outside of the batch loop
    vector_db = Chroma(
        embedding_function=embeddings,
        persist_directory=topic_path
    )
    
    # Add documents in batches with robust error handling
    import time
    from langchain_google_genai._common import GoogleGenerativeAIError
    
    batch_size = 20 # Reduced batch size for free tier
    max_retries = 3
    
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        
        retry_count = 0
        while retry_count < max_retries:
            try:
                vector_db.add_documents(batch)
                print(f"Added batch {i//batch_size + 1}/{(len(chunks)-1)//batch_size + 1} for '{topic}'")
                break
            except GoogleGenerativeAIError as e:
                if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                    retry_count += 1
                    wait_time = 30 * retry_count # Increasing wait time
                    print(f"Rate limit hit. Retrying in {wait_time}s... (Attempt {retry_count}/{max_retries})")
                    time.sleep(wait_time)
                else:
                    return f"Error during ingestion: {str(e)}"
            except Exception as e:
                return f"Unexpected error: {str(e)}"
        
        if retry_count == max_retries:
            return f"Failed to ingest batch after {max_retries} retries due to rate limits."
            
        if i + batch_size < len(chunks):
            time.sleep(10) # 10s delay between successful batches to be safe
            
    return f"Successfully ingested {len(chunks)} chunks into '{topic}' topic."

def route_query(question: str) -> str:
    prompt = f"""
    You are an expert query router. Classify the following user question into exactly one of these topics: 'finance', 'technology', 'marketing', or 'generic'.
    
    Use 'generic' for greetings, introductions, small talk, or general questions that don't require specific internal documentation.
    Use 'finance', 'technology', or 'marketing' ONLY if the question is specifically about those domains.
    
    Return ONLY the topic name as a single word in lowercase.

    Question: {question}
    """
    response = llm.invoke(prompt)
    topic = response.content.strip().lower()
    
    valid_topics = ["finance", "technology", "marketing", "generic"]
    if topic not in valid_topics:
        # Basic keyword fallback
        greetings = ["hi", "hello", "hey", "how are you", "who are you"]
        if any(g in question.lower() for g in greetings): return "generic"
        if "money" in question or "invest" in question: return "finance"
        if "software" in question or "tech" in question: return "technology"
        return "marketing"
    
    return topic

def query_rag(question: str):
    topic = route_query(question)
    print(f"Routing query to: {topic}")
    
    if topic == "generic":
        # Handle generic queries directly with LLM
        prompt = f"The user says: {question}. Please respond in a friendly and helpful manner as a RAG assistant."
        try:
            response = llm.invoke(prompt)
            return response.content
        except Exception as e:
            return f"Error during generic response: {str(e)}"
    
    topic_path = os.path.join(persist_base_directory, topic)
    
    if not os.path.exists(topic_path):
        return f"I'm sorry, I don't have any specific information on {topic} yet. Please ingest some documents first."

    vector_db = Chroma(persist_directory=topic_path, embedding_function=embeddings)
    
    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vector_db.as_retriever(search_kwargs={"k": 3})
    )
    
    try:
        response = chain.invoke({"query": question})
        return f"[{topic.upper()}] {response['result']}"
    except Exception as e:
        return f"Error during query: {str(e)}"