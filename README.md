# Docs RAG Search Assistant

## Project Overview

Docs RAG Search Assistant is an AI-powered question-answering application that uses Retrieval-Augmented Generation (RAG) to answer user questions from uploaded documents, Wikipedia search results, source references, and previous conversation history.

The system uses `gpt-4o-mini` with a ReAct-style agent workflow to decide whether to search uploaded documents, retrieve external knowledge from Wikipedia, use prior chat history, or generate a final source-grounded response.

This project demonstrates practical AI/ML application development using LLMs, document retrieval, agentic reasoning, source attribution, and multi-turn conversational context.

---

## Business Problem

Organizations often store important information across documents, knowledge bases, public references, and previous conversations. Users need a faster way to search this information and receive accurate answers with supporting sources.

This project solves that problem by building a RAG assistant that can:

- Search uploaded documents
- Retrieve relevant Wikipedia context
- Use source references for transparency
- Maintain conversation history for follow-up questions
- Generate grounded answers using an LLM

---

## Key Features

- **Document Question Answering**  
  Answers user questions using uploaded document content.

- **Wikipedia Search Integration**  
  Retrieves external context from Wikipedia when document context is not enough.

- **ReAct Agent Workflow**  
  Uses an agentic reasoning loop to decide which tool or source to use before answering.

- **Source-Grounded Responses**  
  Returns answers with supporting document snippets, Wikipedia sources, or retrieved references.

- **Conversation History Support**  
  Maintains prior user interactions to support follow-up questions and contextual responses.

- **Multi-Source Retrieval**  
  Combines local document search, external search, source metadata, and chat history.

- **Prompt and Retrieval Debugging**  
  Supports testing retrieval quality, prompt behavior, source relevance, and fallback handling.

---

## Tech Stack

| Category | Tools |
|---|---|
| Language | Python |
| LLM | GPT-4o-mini |
| Agent Pattern | ReAct Agent |
| Retrieval | RAG, Document Search |
| External Knowledge | Wikipedia |
| NLP/AI Concepts | Embeddings, Context Retrieval, Prompt Engineering |
| Application Logic | Python modules |
| Development | VS Code, Git, GitHub |
| Documentation | Markdown |

---

## Architecture

```text
User Question
     |
     v
Conversation History Check
     |
     v
ReAct Agent Decision
     |
     |----> Search Uploaded Documents
     |
     |----> Search Wikipedia
     |
     |----> Use Source References
     |
     |----> Use Previous Chat History
     |
     v
Retrieve Relevant Context
     |
     v
Generate Answer with GPT-4o-mini
     |
     v
Return Final Answer with Sources