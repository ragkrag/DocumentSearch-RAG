#######################################################################################
# Streamlit App to create the CREWES Copilot using the Langchain Framework and OpenAI #
#######################################################################################

# Langchain Imports
from langchain_community.vectorstores import Chroma
from langchain_community.chat_message_histories import StreamlitChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

# Streamlit Imports
import streamlit as st
import yaml

# Initialize the Streamlit app
st.set_page_config(page_title = "CREWES Copilot", layout = "wide", page_icon = "./images/CCL.png")
st.title("CREWES Copilot")

# Load the API Key securely
OPENAI_API_KEY = yaml.safe_load(open("info.yml"))["openai"]

# Set up Chat Memory
msgs = StreamlitChatMessageHistory(key = "langchain_messages")
if len(msgs.messages) == 0:
    msgs.add_ai_message("How can I help you?")

view_messages = st.expander("View the message contents in session state")

def create_rag_chain(api_key):
    
    embedding_function = OpenAIEmbeddings(
        model = "text-embedding-3-small",
        api_key = api_key,
        chunk_size = 500,
    )
    vectorstore = Chroma(
        persist_directory = "./data/chroma_CREWES.db",
        embedding_function = embedding_function
    )
    
    retriever = vectorstore.as_retriever(search_kwargs = {"k": 6})
    
    llm = ChatOpenAI(
        model = "gpt-4o-mini", 
        temperature = 0.7, 
        api_key = api_key,
        max_tokens = 4000,
    )

    contextualize_q_system_prompt = """Given a chat history and the latest user question \
    which might reference context in the chat history, formulate a standalone question \
    which can be understood without the chat history. Do NOT answer the question, \
    just reformulate it if needed and otherwise return it as is."""
    
    contextualize_q_prompt = ChatPromptTemplate.from_messages([
        ("system", contextualize_q_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    
    history_aware_retriever = create_history_aware_retriever(llm, retriever, contextualize_q_prompt)

    # Creating a "Chain-of-Thought" system prompt for the QA System
    qa_system_prompt = """You are an assistant, called CREWES Copilot, for question-answering tasks. \
    Use the following pieces of retrieved context to answer the question. \
    Do not answer the question if it is not present in the context. \
    If you don't know the answer, just say that the CREWES Copilot doesn't have enough information to answer the question. \
    Use equations (in markdown format) whenever necessary. \
    The equations must be between $$, and between $ for the equations, symbols, and definitions that are inside a sentence. \
    Return the answer in markdown format and must be compatible with the streamlit markdown render (even equations).\
    Give the references (references and the pdf file it came from, including the page number. Remove "pdf////" from the file name) to the answer as bullet points.\

    {context}"""
    
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", qa_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}")
    ])
    
    question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
    
    # Combine both RAG + Chat Message History
    rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

    return RunnableWithMessageHistory(
        rag_chain,
        lambda session_id: msgs,
        input_messages_key = "input",
        history_messages_key = "chat_history",
        output_messages_key = "answer",
    )

rag_chain = create_rag_chain(OPENAI_API_KEY)

# Render current messages from StreamlitChatMessageHistory
for msg in msgs.messages:
    st.chat_message(msg.type).write(msg.content)

if question := st.chat_input("Enter your Geophysical question here:", key = "query_input"):
    with st.spinner("Thinking..."):
        st.chat_message("human").write(question)     
           
        response = rag_chain.invoke(
            {"input": question}, 
            config={
                "configurable": {"session_id": "any"}
            },
        )
  
        st.chat_message("ai").markdown(response["answer"])
