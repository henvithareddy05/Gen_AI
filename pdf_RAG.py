from langchain_ollama import ChatOllama
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.messages import HumanMessage, AIMessage

#1. Start the local LLM
llm = ChatOllama(
    model = "llama3.2:3b",
    base_url = "http://localhost:11434",
    temperature = 0.2,
)
print("Local LLM started successfully.")

#2. Load the PDF document
loader = PyPDFLoader("Henvitha professional_cv.pdf")
pages = loader.load()
print(f"Loaded {len(pages)} pages from the PDF document.")

#3. Chunking
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)
chunks = text_splitter.split_documents(pages)
print(f"Split into {len(chunks)} chunks.")

#4. Embedding
embeddings = OllamaEmbeddings(model = "nomic-embed-text:latest")

#5. Store in vector database
vectorstore = Chroma.from_documents(documents=chunks, embedding=embeddings, persist_directory="./vector_db")
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
print("Documents embedded and stored in vector database.")

#6. LLM for processing the extracted content
prompt = ChatPromptTemplate.from_messages([
    ("system", """
    You are a CV assistant and knowledgeable AI assistant.
    Answer questions about Henvitha using ONLY the retrieved CV context.
    Answer general questions using your own knowledge.
    Rules:
    1. Answer only what the user asks.
    2. Never invent qualifications or experience.
    3. If information is missing, say it is not
       available in the CV.
    4. Do not confuse skills with qualifications.
    5. do not give false or misleading information.
    6. Give clear, accurate and relevant answers.
    7. Follow the user's requested answer length.
    8. If the user asks for a summary, provide a concise summary of the document.
    9. If user asks for general knowledge, answer using your own knowledge, no need to refer to the document and directly give your own answer.

    Context:
    {context}
    """),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}")
])

chat_history = []
print("\n Conversation with pdf_RAG started. Type 'exit' to end the conversation.")

#7. conversation loop
while True:
    user_input = input("User: ")
    if user_input.lower() == "exit":
        print("Exiting the conversation.")
        break

    # Retrieve relevant chunks from the vector database
    retrived_docs = retriever.invoke(user_input)
    context = " \n".join([doc.page_content for doc in retrived_docs])
    chat_history.append(HumanMessage(content=user_input))
    response = llm.invoke(prompt.format(history=chat_history, context=context, input=user_input))
    chat_history.append(AIMessage(content=response.content))
    print(f"Assistant: {response.content}\n")