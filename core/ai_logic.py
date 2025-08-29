from langchain_core.documents import Document
import os
import json
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.chains.summarize import load_summarize_chain
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain_core.output_parsers import JsonOutputParser

# Load API Key
load_dotenv()
os.environ['OPENAI_API_KEY'] = os.getenv("OPENAI_API_KEY")

def extract_text_from_pdf(pdf_path):
    """Extracts text from a PDF file."""
    loader = PyPDFLoader(pdf_path)
    pages = loader.load_and_split()
    return "".join(page.page_content for page in pages)

def get_summary(text):
    """Generates a summary of the provided text."""
    llm = ChatOpenAI(temperature=0, model_name="gpt-3.5-turbo")

    # Create a list of Document objects that LangChain expects
    docs = [Document(page_content=text)]

    # Set up the chain
    chain = load_summarize_chain(llm, chain_type="stuff")

    # Use the modern .invoke() method with the correct input format
    result = chain.invoke({"input_documents": docs})

    return result["output_text"]

def get_flashcards(text):
    """Generates flashcards from the provided text using a JSON parser."""
    parser = JsonOutputParser()
    llm = ChatOpenAI(temperature=0.3, model_name="gpt-3.5-turbo")

    prompt_template = """
    You are an expert in creating study materials. Based on the following text, generate a list of 5-10 flashcards.
    Each flashcard should have a 'front' (a question or a term) and a 'back' (the answer or definition).

    {format_instructions}

    Here is the text:
    ---
    {text}
    ---
    """

    prompt = PromptTemplate(
        template=prompt_template, 
        input_variables=["text"],
        partial_variables={"format_instructions": parser.get_format_instructions()}
    )

    chain = prompt | llm | parser

    try:
        flashcards = chain.invoke({"text": text})
        return flashcards
    except Exception as e:
        # This will print the error to your console for debugging
        print(f"An error occurred while generating flashcards: {e}")
        return [{"front": "Error", "back": "Could not generate valid flashcards. The AI's response may have been malformed."}]


def create_vector_store(text):
    """Creates a FAISS vector store from text for Q&A."""
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_text(text)
    
    embeddings = OpenAIEmbeddings()
    vector_store = FAISS.from_texts(chunks, embedding=embeddings)
    return vector_store

def get_answer_from_document(vector_store, question):
    """Gets an answer to a question from the document's vector store."""
    llm = ChatOpenAI(model_name="gpt-3.5-turbo")
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vector_store.as_retriever()
    )
    answer = qa_chain.invoke(question)
    return answer.get("result", "Could not find an answer.")