import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from operator import itemgetter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_pinecone import PineconeVectorStore
from langchain_core.messages import HumanMessage

load_dotenv()

# def main():
#     loader = TextLoader("/home/dinesh/Documents/langchain-course/mediumblog.txt")
#     document = loader.load()
#
#     print("splitting document...")
#     text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
#     texts = text_splitter.split_documents(document)
#
#     print(f"saving {len(texts)} chunks...")
#
#     print("loading embeddings...")
#     embeddings = OpenAIEmbeddings(openai_api_key=os.environ["OPENAI_API_KEY"])
#
#     print("saving embeddings...")
#     PineconeVectorStore.from_documents(texts, embeddings, index_name=os.environ["INDEX_NAME"])
#
#     print("finish")



print("Initializing components...")

embeddings = OpenAIEmbeddings()
llm = ChatOpenAI()

vectorstore = PineconeVectorStore(index_name=os.environ["INDEX_NAME"], embedding=embeddings)

retriever = vectorstore.as_retriever(seacrh_kwargs={"k": 3})
# as_retriever -> converts the vector store into retriever interface to perform document similarity search.

prompt_template = ChatPromptTemplate.from_template(
    """
        Answer the question based on the given context.

        {context}

        Question: {question}

        provide a detailed answer:
    """
)

def format_docs(docs):
    """formats the list of docs into a single string."""
    return "\n\n".join(doc.page_content for doc in docs)

def retrival_chain_without_LCEL(query: str):

    # step 1: retrieve 3 nearest neighbours of query.
    docs = retriever.invoke(query)  # returns list of docs

    # step 2: convert the list of docs into single unified string
    context = format_docs(docs) # regular python function

    # step 3: format/inject these query and context into prompt
    prompt = prompt_template.format_messages(context=context, question=query)

    # step 4: execute the llm with the prompt
    # note: llm.invoke will take list but here is automatically converted to list
    response = llm.invoke(prompt)

    return response.content

def retrival_chain_with_LCEL(): # this will return a chain
    retrival_chain = (
        RunnablePassthrough.assign(
            context=itemgetter("question") | retriever | format_docs
        ) |
        prompt_template |
        llm |
        StrOutputParser()
    )
    return retrival_chain
# here the format_doc(regular function) -> the langchain converts into runnable lambda
# RunnablePassThrough.assign -> creates a new dictionary that is added to the original dict
# StrOutputParser -> returns the response.content(normally the llm will return a response but we need the response.content)


if __name__ == "__main__":
    query = "What is pinecone in machine learning"

    print("generating response without RAG")
    response = llm.invoke([HumanMessage(content=query)])
    print(response.content)

    print("Generating response with RAG but without LCEL")
    result_without_lcel = retrival_chain_without_LCEL(query)
    print(result_without_lcel)

    print("Generating response with RAG but with LCEL")
    chain = retrival_chain_with_LCEL()
    result_with_lcel = chain.invoke({"question": query})
    print(result_with_lcel)

