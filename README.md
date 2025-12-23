# LangChain Tutorials: Vector Retrievers & Chatbots

This repository contains two tutorials demonstrating how to build LLM-powered applications using **LangChain**. The first focuses on **RAG (Retrieval-Augmented Generation)** using vector stores, while the second focuses on building **stateful Chatbots** with memory.

## 🛠️ Environment Setup

To set up the environment for these notebooks, run the following commands in your terminal:

```bash
# Create a new virtual environment with Python 3.10
conda create -p venv python==3.10 -y

# Activate the virtual environment
conda activate venv/

# Install the necessary dependencies (based on the notebooks)
pip install -q langchain langchain-chroma langchain_groq langchain_huggingface langchain_community python-dotenv

```


## 📂 File 1: `1-chatbots.ipynb`

### **Overview**

This notebook explains how to build a chatbot that "remembers" past interactions using Message History.

### **Libraries Used**

* **`langchain-groq`**: Interface for the Chat Model.
* **`langchain_community`**: Contains utility classes like `ChatMessageHistory` for managing chat sessions.
* **`langchain_core`**: Provides base classes for messages (`HumanMessage`, `AIMessage`) and runnables.

### **Code Walkthrough**

#### **1. Basic Chat Model (Stateless)**

* **Code**: `model.invoke([...])`
* **Observation**: The notebook first shows that the model is **stateless**. If you tell it your name in one turn, and ask "What is my name?" in the next distinct API call, it forgets because it treats every call independently.

#### **2. Adding Message History (Stateful)**

* **Code**: `RunnableWithMessageHistory` and `get_session_history`
* **Purpose**:
* `get_session_history(session_id)`: Creates a dictionary (`store`) to save chat logs for different users/sessions.
* `RunnableWithMessageHistory`: Wraps the model. Before sending a new question to the LLM, it automatically fetches the previous conversation history for that `session_id` and appends it to the prompt.



#### **3. Session Management**

* **Demonstration**:
* **Session `chat1**`: The user introduces themselves as "Shivanshu". The bot remembers this for future queries within `chat1`.
* **Session `chat2**`: A completely new history. The bot does *not* know "Shivanshu" here.
* **Session `chat2**`: The user introduces themselves as "John". The bot now remembers "John" for this specific session.



#### **4. Prompt Templates**

* **Code**: `ChatPromptTemplate` with `MessagesPlaceholder`
* **Purpose**: Instead of sending raw messages, this structures the input.
* **System Message**: Sets the behavior ("You are a helpful assistant...").
* **MessagesPlaceholder**: A slot where the dynamic history of the conversation is injected automatically.



#### **5. Managing Conversation Size (Trimming)**

* **Code**: `trim_messages`
* **Purpose**: LLMs have a limit on how much text they can process (Context Window).
* **Logic**:
* `max_tokens=40`: Keeps only the last ~40 tokens of the conversation.
* `strategy="last"`: Keeps the most recent messages, discarding old ones to save space.
* This ensures the chatbot can run indefinitely without crashing due to "context overflow".



#### **6. Final Chain Construction**

The final chatbot combines all elements:

1. **Trimmer**: Shortens history.
2. **Prompt**: Adds system instructions.
3. **Model**: Generates response.
4. **History**: Saves the new interaction to the `store`.




---

## 📂 File 2: `vectorretriever.ipynb`

### **Overview**

This notebook demonstrates how to ingest data, store it in a vector database, and retrieve it to augment an LLM's responses (RAG).

### **Libraries Used**

* **`langchain`**: The core framework for building LLM applications.
* **`langchain-chroma`**: Integrates **ChromaDB**, an open-source vector store, to save and query embeddings.
* **`langchain_groq`**: Provides the interface to interact with **Groq's** high-speed LLM inference engine.
* **`langchain_huggingface`**: Used to access open-source embedding models (like `all-MiniLM-L6-v2`) from Hugging Face.
* **`python-dotenv`**: Loads environment variables (like API keys) from a `.env` file for security.

### **Code Walkthrough**

#### **1. Setup & API Keys**

The code initializes the environment by loading the `GROQ_API_KEY` and `HF_TOKEN` (Hugging Face) from the `.env` file. It then initializes the **ChatGroq** LLM model (`groq/compound`).

#### **2. Document Creation**

LangChain uses a `Document` abstraction to handle text.

* **Code**: `Document(page_content="...", metadata={...})`
* **Purpose**: Creates dummy data (facts about animals) to simulate a knowledge base. Metadata is added (e.g., `{"source": "mammal-pets-doc"}`) to help filter data later if needed.

#### **3. Embeddings**

* **Code**: `HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")`
* **Purpose**: Converts the text documents into numerical vectors (embeddings). This specific model is lightweight and effective for semantic similarity.

#### **4. Vector Store (Chroma)**

* **Code**: `Chroma.from_documents(...)`
* **Purpose**: Takes the documents and their embeddings and stores them in an in-memory Chroma database.
* **Functionality**:
* `similarity_search("cat")`: Finds documents semantically close to the query "cat".
* `similarity_search_with_score("cat")`: Returns documents with a "distance" score (lower score = higher similarity).



#### **5. Retrievers**

* **Code**: `vectorstore.as_retriever(...)`
* **Purpose**: Converts the vector store into a **Runnable** component that can be easily plugged into LangChain chains. It is configured to return the top 1 result (`k=1`).

#### **6. RAG Chain**

This acts as the final application logic:

* **Prompt**: A template instructing the AI to "Answer this question using the provided context only."
* **Chain**: `rag_chain = { "context": retriever, "question": RunnablePassthrough() } | prompt | llm`
* **Flow**:
1. User asks "tell me about dogs".
2. `retriever` fetches relevant info about dogs from the vector store.
3. `prompt` combines the question and the fetched context.
4. `llm` generates the final answer based *only* on the retrieved facts.



---"# 1-Langchain-Basic" 
