import streamlit as st #ui
from PyPDF2 import PdfReader # pdf data
from langchain_text_splitters import RecursiveCharacterTextSplitter #chunks
from langchain_google_genai import GoogleGenerativeAIEmbeddings #embedding
from langchain_community.vectorstores import FAISS #vector storing
from langchain_google_genai import ChatGoogleGenerativeAI #integrating llm
from langchain.chains.combine_documents import create_stuff_documents_chain #chaining
from langchain_core.prompts import ChatPromptTemplate

GOOGLE_API_KEY = "your_actual_key_here"

st.header("Insight Engine")
st.write("Stop searching. Start asking.❤️")

with st.sidebar:
    title = st.title("Document Vault")
    file = st.file_uploader(
                            label = "Upload a PDF to begin analysis and start asking questions.",
                            type= "pdf",
                            accept_multiple_files = False
        #file loading done
    )

#extraction of pages then from pages, text is extracted
if file is not None:
    reader = PdfReader(file)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
        #st.write(text)

#breaking into smaller chunks
    splitter = RecursiveCharacterTextSplitter(separators=["\n"], chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_text(text)
    #st.write(chunks)

#generating embeddings blueprint
    embedd = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-2",
        google_api_key=GOOGLE_API_KEY,
        task_type="retrieval_document"  # Highly recommended for vector store creation
    )
    # st.write(type(embedd))

# first chunks are feed into Gemini and get embedded then stores in vector_store
    Vector_Store = FAISS.from_texts(chunks, embedd) # here from.texts tells that "I want to create a brand new, fully functioning Vector Store from a list of raw texts."

    # input user query
    user_query = st.text_input(" Type your query here ")

    # semantic search from vector store - finding similarities between pdf and query so that mapping and finding goes easy
    if user_query:
        matching_chunks = Vector_Store.similarity_search(user_query)

        #define llm
        llm = ChatGoogleGenerativeAI(
            google_api_key=GOOGLE_API_KEY,
            max_output_tokens=1024,
            temperature=0,  # Deterministic, factual responses
            model="gemini-2.5-flash"  # Works flawlessly for text generation/chat tasks
        )
        # acts as interface for the models Gemini 2.5 Flash etc

        #generating response

        #customized prompt so that to stay in context
        customized_prompt = ChatPromptTemplate.from_template("""
        You are my assistant tutor. Answer the question based on the following context and
        if you did not get the context simply say "Vamshi! i dont know" :
        {context}
         Question: {input}
        """)

        chain = create_stuff_documents_chain(llm, customized_prompt)
        output = chain.invoke({"context": matching_chunks, "input": user_query})
        st.write(output)
        #stuff is for basic one when there is no large amount of data / chunks it just mix embeddings form user query and embeddings from PDF and pass directly to llm