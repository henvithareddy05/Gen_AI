import os
import getpass
from langchain_google_genai import ChatGoogleGenerativeAI,GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader,TextLoader,Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
#1. start LLM
gapi_key=os.getenv("Google_API_KEY")
if not gapi_key:
    gapi_key = getpass.getpass("Enter your Gemini API key: ").strip()
if not gapi_key:
    raise RuntimeError("A Gemini API key is required")
llm=ChatGoogleGenerativeAI(
    model="gemini-3.6-flash",
    google_api_key=gapi_key,
    temperature=0.2
    )
print("Local LLM Started")
#2.Load the documents
DATA_PATH=".\Knowledge"
documents=[]
for file in os.listdir(DATA_PATH):
    print(f"Processing file:{file}")
   #for Processing the pdf 
    if file.endswith(".pdf"):
        loader=PyPDFLoader(os.path.join(DATA_PATH,file))
        documents.extend(loader.load())
   #For processing the .txt
    elif file.endswith(".txt"):
        loader=TextLoader(os.path.join(DATA_PATH,file))
        documents.extend(loader.load())
   #For processing the .docx
    elif file.endswith(".docx"):
        loader=Docx2txtLoader(os.path.join(DATA_PATH,file))
        documents.extend(loader.load())
   #For processing the .md
    elif file.endswith(".md"):
        loader=TextLoader(os.path.join(DATA_PATH,file),encoding="utf-8")
        documents.extend(loader.load())     

    else:
        print(f"unsupported file format :{file}")
print(f"loaded {len(documents)} documents from the folder")
#3. Chunking
text_splitter=RecursiveCharacterTextSplitter(chunk_size=100,chunk_overlap=50)
chunks=text_splitter.split_documents(documents)
print(f"Total {len(chunks)} chunks created from {len(documents)} documents")
#4. Embedding
embeddings=GoogleGenerativeAIEmbeddings(model="gemini-embedding-001",google_api_key=gapi_key)
#5. Vector Databases
vectorstores=Chroma.from_documents(documents=chunks,embedding=embeddings,persist_directory="./vector_db")
retriever=vectorstores.as_retriever(search_kwargs={"k":2})
print("Vector Databases created successfully")
#6. LLM for processing
prompt=ChatPromptTemplate([
    ("system", """
    you are a helpful assistant that can process uploaded documents and give useful answers.
    If the user asks queries based on the documents uploaded, answer using ONLY the retrieved context from the documents.
    If the user asks general knowledge questions, answer using your own knowledge.
    dont give the false information
    context:{context}
    history:{history}
    """),
    ("user","{input}")
])
chat_history=[]
print("\n Hello, RAG Conversation started. Type 'exit' to end the conversation.\n")
#7. Conversation Loop
while True:
    user_input=input("User: ")
    if user_input.lower()=="exit":
        print("Conversation ended ,see you soon")
        break
    retrieved_docs=retriever.invoke(user_input)
    context="\n".join([doc.page_content for doc in retrieved_docs])
    chat_history.append(HumanMessage(content=user_input))
    response=llm.invoke(prompt.format(history=chat_history,context=context,input=user_input))
    if isinstance(response.content, str):
        response_text = response.content
    elif isinstance(response.content, list):
        response_text = "\n".join(
            block["text"]
            for block in response.content
            if isinstance(block, dict) and isinstance(block.get("text"), str)
        )
    else:
        raise TypeError(f"Unexpected Gemini response content: {type(response.content).__name__}")
    chat_history.append(AIMessage(content=response_text))
    print(f"Assistant: {response_text}\n")