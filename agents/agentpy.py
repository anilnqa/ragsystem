"""
RAG System Agent Module - Multi-Document Support

This module implements a Retrieval-Augmented Generation (RAG) system using LangChain,
FAISS for vector storage, and Ollama for the language model. It supports multiple documents
with metadata tracking, enabling question-answering with specific document references.

Features:
    - Support for multiple text documents
    - Document metadata tracking and source attribution
    - Semantic search across multiple documents
    - Query filtering by document reference
    - Persistent vector store management

Example:
    Basic usage with multiple documents::
    
        from agentpy import run_rag_system_multi_doc
        answer = run_rag_system_multi_doc(
            "How to install openclaw?",
            document_paths=['doc1.txt', 'doc2.txt']
        )
        
        # Query with specific document reference
        answer = run_rag_system_multi_doc(
            "How to install openclaw?",
            document_paths=['doc1.txt', 'doc2.txt'],
            document_filter="doc1.txt"
        )
"""

from dotenv import load_dotenv
import os
from pathlib import Path
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough


def load_documents(file_path: str, document_name: str = None) -> list:
    """
    Load documents from a text file with metadata.
    
    Loads documents from the specified file path using TextLoader with UTF-8 encoding.
    Adds document name as metadata for source attribution.
    
    Args:
        file_path (str): Path to the text document to load.
        document_name (str, optional): Name/reference for the document. 
            If None, uses the filename. Defaults to None.
    
    Returns:
        list: List of loaded Document objects with metadata.
    
    Raises:
        RuntimeError: If the file cannot be loaded or doesn't exist.
    
    Example:
        >>> docs = load_documents('agents/data/my_document.txt', document_name='UserGuide')
        >>> print(f"Loaded {len(docs)} documents from {docs[0].metadata['source']}")
    """
    if document_name is None:
        document_name = Path(file_path).stem
    
    loader = TextLoader(file_path, encoding='utf-8')
    documents = loader.load()
    
    # Add document metadata for tracking
    for doc in documents:
        doc.metadata['document_name'] = document_name
        doc.metadata['source_file'] = file_path
    
    return documents


def load_multiple_documents(file_paths: list, document_names: list = None) -> list:
    """
    Load multiple documents from multiple files.
    
    Loads multiple text documents and adds metadata to track which document
    each chunk came from. This enables filtering and attribution in queries.
    
    Args:
        file_paths (list): List of paths to text documents.
        document_names (list, optional): List of names/references for each document.
            If None, uses filenames. Defaults to None.
    
    Returns:
        list: Combined list of Document objects with metadata from all files.
    
    Raises:
        ValueError: If document_names provided but length doesn't match file_paths.
    
    Example:
        >>> docs = load_multiple_documents(
        ...     ['doc1.txt', 'doc2.txt'],
        ...     ['Documentation', 'Guide']
        ... )
        >>> print(f"Loaded {len(docs)} total documents")
    """
    if document_names is not None and len(document_names) != len(file_paths):
        raise ValueError("document_names must have same length as file_paths")
    
    all_documents = []
    for idx, file_path in enumerate(file_paths):
        doc_name = document_names[idx] if document_names else None
        docs = load_documents(file_path, document_name=doc_name)
        all_documents.extend(docs)
    
    return all_documents


def split_documents(documents: list, chunk_size: int = 500, chunk_overlap: int = 50) -> list:
    """
    Split documents into smaller chunks for processing.
    
    Splits long documents into manageable chunks using RecursiveCharacterTextSplitter
    while preserving metadata for source attribution.
    
    Args:
        documents (list): List of Document objects to split.
        chunk_size (int): Maximum number of characters per chunk. Defaults to 500.
        chunk_overlap (int): Number of characters to overlap between chunks. Defaults to 50.
    
    Returns:
        list: List of split Document objects with preserved metadata.
    
    Example:
        >>> chunks = split_documents(documents, chunk_size=500, chunk_overlap=50)
        >>> print(f"Created {len(chunks)} chunks")
    """
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    document_chunks = splitter.split_documents(documents)
    return document_chunks


def initialize_embeddings(model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    """
    Initialize HuggingFace embeddings model.
    
    Creates an embeddings model using HuggingFace's pre-trained sentence transformers.
    The default model is lightweight and provides good performance for semantic search.
    
    Args:
        model_name (str): HuggingFace model identifier. 
            Defaults to "sentence-transformers/all-MiniLM-L6-v2" (lightweight and fast).
    
    Returns:
        HuggingFaceEmbeddings: Initialized embeddings model.
    
    Example:
        >>> embeddings = initialize_embeddings()
        >>> embedding_vector = embeddings.embed_query("sample text")
    """
    embeddings = HuggingFaceEmbeddings(model_name=model_name)
    return embeddings


def create_vector_store(documents: list, embeddings, index_path: str = "agents/data/faiss_index"):
    """
    Create and save FAISS vector store from documents.
    
    Converts document chunks into vector embeddings using the provided embedding model,
    then stores them in a FAISS vector database for efficient similarity search.
    Document metadata is preserved for source attribution.
    
    Args:
        documents (list): List of Document objects to embed and store.
        embeddings: HuggingFaceEmbeddings or compatible embedding model instance.
        index_path (str): Path where to save the FAISS index. Defaults to "agents/data/faiss_index".
    
    Returns:
        FAISS: FAISS vector store instance with loaded documents and metadata.
    
    Example:
        >>> vector_store = create_vector_store(chunks, embeddings)
        >>> similar_docs = vector_store.similarity_search("query", k=3)
    """
    vector_store = FAISS.from_documents(documents, embeddings)
    vector_store.save_local(index_path)
    return vector_store


def initialize_llm(model_name: str = "llama3.2:1b", temperature: float = 0.3):
    """
    Initialize Ollama language model.
    
    Creates a connection to an Ollama LLM instance running locally.
    Ollama must be running on your system for this to work.
    
    Args:
        model_name (str): Name of the Ollama model to use. Defaults to "llama3.2:1b".
        temperature (float): Temperature parameter for response generation (0-1).
            Lower values make output more deterministic. Defaults to 0.3.
    
    Returns:
        Ollama: Initialized Ollama language model instance.
    
    Note:
        Ensure Ollama is installed and running before calling this function.
        You can start Ollama with: ollama serve
    
    Example:
        >>> llm = initialize_llm(temperature=0.3)
        >>> response = llm.invoke("What is AI?")
    """
    llm = Ollama(
        model=model_name,
        temperature=temperature
    )
    return llm


def format_docs(docs: list) -> str:
    """
    Format retrieved documents for LLM context.
    
    Concatenates the content of multiple documents with source attribution.
    Shows which document each chunk came from for transparency.
    
    Args:
        docs (list): List of Document objects to format.
    
    Returns:
        str: Formatted string with document contents and source attribution.
    
    Example:
        >>> formatted_context = format_docs(retrieved_docs)
        >>> print(formatted_context)
    """
    formatted = []
    for doc in docs:
        doc_name = doc.metadata.get('document_name', 'Unknown')
        formatted.append(f"[Source: {doc_name}]\n{doc.page_content}")
    
    return "\n\n".join(formatted)


def create_retriever_with_filter(vector_store, document_filter: str = None, k: int = 3):
    """
    Create a retriever with optional document filtering.
    
    Creates a retriever from the vector store that can optionally filter results
    to only include chunks from a specific document by document name/reference.
    
    Args:
        vector_store (FAISS): FAISS vector store instance.
        document_filter (str, optional): Document name to filter by. 
            If None, searches across all documents. Defaults to None.
        k (int): Number of documents to retrieve. Defaults to 3.
    
    Returns:
        Runnable: Retriever that can be used in a chain.
    
    Example:
        >>> retriever = create_retriever_with_filter(vector_store, document_filter="Guide")
        >>> docs = retriever.invoke("sample query")
    """
    if document_filter is None:
        # Return standard retriever without filtering
        return vector_store.as_retriever(search_kwargs={"k": k})
    
    # Create filtered retriever
    def filtered_search(query: str):
        # Search all documents first
        all_docs = vector_store.similarity_search(query, k=k*2)
        # Filter by document name
        filtered = [doc for doc in all_docs 
                   if doc.metadata.get('document_name') == document_filter]
        return filtered[:k]
    
    return filtered_search


def create_qa_chain(retriever, llm, include_sources: bool = True):
    """
    Create a retrieval-augmented question-answering chain.
    
    Combines a retriever with an LLM using LangChain Expression Language (LCEL)
    to create an end-to-end QA pipeline. The chain retrieves relevant documents,
    shows their sources, and feeds them as context to the LLM.
    
    Args:
        retriever: Retriever function or object that returns documents.
        llm (Ollama): Language model instance for generating answers.
        include_sources (bool): Whether to show document sources. Defaults to True.
    
    Returns:
        Runnable: LangChain chain that accepts a query and returns an answer.
    
    Example:
        >>> qa_chain = create_qa_chain(retriever, llm)
        >>> answer = qa_chain.invoke("What is machine learning?")
    """
    if include_sources:
        template = """You are a helpful assistant. Answer the following question based on the provided context.
Show the source document name when referencing information.

Context (with sources): {context}

Question: {question}

Answer:"""
    else:
        template = """You are a helpful assistant. Answer the following question based on the provided context:

Context: {context}

Question: {question}

Answer:"""
    
    prompt = ChatPromptTemplate.from_template(template)
    
    qa_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return qa_chain


def run_rag_system(query: str):
    """
    Main entry point for the RAG system (single document).
    
    Orchestrates the entire RAG pipeline for a single document:
    1. Loads document from disk
    2. Splits it into chunks
    3. Creates embeddings and vector store
    4. Initializes the LLM
    5. Creates the QA chain
    6. Processes the user query
    
    Args:
        query (str): User's question or query to answer.
    
    Returns:
        str: The LLM-generated answer based on the document.
    
    Example:
        >>> answer = run_rag_system("How to install openclaw?")
        >>> print(answer)
    """
    # Load and process documents
    documents = load_documents('agents/data/my_document.txt')
    document_chunks = split_documents(documents, chunk_size=500, chunk_overlap=50)
    
    # Initialize embeddings and create vector store
    embeddings = initialize_embeddings()
    vector_store = create_vector_store(document_chunks, embeddings)
    
    # Initialize LLM
    llm = initialize_llm(model_name="llama3.2:1b", temperature=0.3)
    
    # Create retriever and QA chain
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    qa_chain = create_qa_chain(retriever, llm)
    
    # Get response
    response = qa_chain.invoke(query)
    return response


def run_rag_system_multi_doc(query: str, document_paths: list, document_names: list = None, 
                             document_filter: str = None, index_path: str = "agents/data/faiss_index_multi"):
    """
    Main entry point for multi-document RAG system.
    
    Orchestrates the entire RAG pipeline for multiple documents:
    1. Loads multiple documents from disk with metadata
    2. Splits them into chunks while preserving source info
    3. Creates embeddings and unified vector store
    4. Initializes the LLM
    5. Creates the QA chain with optional filtering
    6. Processes the user query with source attribution
    
    Args:
        query (str): User's question or query to answer.
        document_paths (list): List of paths to document files to load.
        document_names (list, optional): List of human-readable names for each document.
            If None, uses filenames. Defaults to None.
        document_filter (str, optional): Filter results to a specific document.
            If provided, query will only search within this document. Defaults to None.
        index_path (str): Path where to save/load the FAISS index. 
            Defaults to "agents/data/faiss_index_multi".
    
    Returns:
        dict: Dictionary with keys:
            - 'answer': The LLM-generated answer
            - 'sources': List of source documents used
            - 'filtered_by': Document filter used, if any
    
    Example:
        >>> result = run_rag_system_multi_doc(
        ...     "How to install openclaw?",
        ...     document_paths=['doc1.txt', 'doc2.txt'],
        ...     document_names=['Installation Guide', 'Quick Start'],
        ...     document_filter=None
        ... )
        >>> print(result['answer'])
        >>> print(f"Sources: {result['sources']}")
    """
    # Load and process multiple documents
    documents = load_multiple_documents(document_paths, document_names)
    document_chunks = split_documents(documents, chunk_size=500, chunk_overlap=50)
    
    # Initialize embeddings and create vector store
    embeddings = initialize_embeddings()
    vector_store = create_vector_store(document_chunks, embeddings, index_path=index_path)
    
    # Initialize LLM
    llm = initialize_llm(model_name="llama3.2:1b", temperature=0.3)
    
    # Create retriever with optional filtering
    retriever = create_retriever_with_filter(vector_store, document_filter=document_filter, k=3)
    
    # Create QA chain with source attribution
    qa_chain = create_qa_chain(retriever, llm, include_sources=True)
    
    # Get response
    response = qa_chain.invoke(query)
    
    # Extract sources from retrieval
    retrieved_docs = retriever(query) if callable(retriever) else vector_store.similarity_search(query, k=3)
    sources = list(set([doc.metadata.get('document_name', 'Unknown') for doc in retrieved_docs]))
    
    return {
        'answer': response,
        'sources': sources,
        'filtered_by': document_filter,
        'query': query
    }


if __name__ == "__main__":
    # Example usage - single document
    print("=== Single Document RAG ===")
    query = "How to install openclaw?"
    response = run_rag_system(query)
    print(response)
    print("\n" + "="*50 + "\n")
    
    # Example usage - multiple documents
    print("=== Multi-Document RAG ===")
    document_files = [
        'agents/data/my_document.txt',
        # Add more documents here
    ]
    
    # Dynamically generate document names from file paths
    document_names = [Path(doc).stem for doc in document_files]
    
    result = run_rag_system_multi_doc(
        query,
        document_paths=document_files,
        document_names=document_names,
        document_filter=None  # Search across all documents
    )
    
    print(f"Query: {result['query']}")
    print(f"Answer: {result['answer']}")
    print(f"Sources: {result['sources']}")
    print(f"Filtered by: {result['filtered_by']}")