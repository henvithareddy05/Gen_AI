import os
from langchain_ollama import ChatOllama
from langchain_community.document_loaders import PyPDFLoader,TextLoader,Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
#1. start LLM
llm=ChatOllama(
    model="llama3.2:1b",
    base_url="http://localhost:11434",
    temperature=0.2,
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
embeddings=OllamaEmbeddings(model="nomic-embed-text:latest")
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
    user_input=input("Enter your queries: ")
    if user_input.lower()=="exit":
        print("Thank you for using RAG system. See You soon!")
        break
    retrieved_docs=retriever.invoke(user_input)
    context="\n".join([doc.page_content for doc in retrieved_docs])
    chat_history.append(HumanMessage(content=user_input))
    response=llm.invoke(prompt.format(history=chat_history,context=context,input=user_input))
    chat_history.append(AIMessage(content=response.content))
    print(f"Assistant: {response.content}\n")