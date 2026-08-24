from dataclasses import dataclass
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph, add_messages
from langgraph.runtime import Runtime

from lky_chatbot.vector_store import VectorStoreManager


@dataclass
class RetrieverConfig:
    collection_name: str
    search_type: str
    search_kwargs: dict[str, Any]


class RAGState(TypedDict):
    questions: Annotated[list[AnyMessage], add_messages]
    rewritten_question: str
    documents: str
    response: str


class RAGGraph:
    def __init__(
        self,
        llm: ChatGoogleGenerativeAI,
        vector_store: VectorStoreManager,
    ):
        self.llm = llm
        self.vector_store = vector_store

        self.graph = self._build_graph()

    def _rewriter_node(self, state: RAGState):
        system_prompt = """[ROLE]
        You are a question rewriting assistant.

        [INSTRUCTIONS]
        - Rewrite the latest question so that it is self-contained and can be understood without the question history.
        - Do not answer the question."""

        rewriter_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", system_prompt),
                ("placeholder", "{questions}"),
            ]
        )

        rewriter = rewriter_prompt | self.llm | StrOutputParser()  # type: ignore
        response = rewriter.invoke({"questions": state["questions"]})

        return {"rewritten_question": response}

    def _retriever_node(
        self,
        state: RAGState,
        runtime: Runtime[RetrieverConfig],
    ):
        retriever = self.vector_store.retrieve_documents(
            collection_name=runtime.context.collection_name,
            search_type=runtime.context.search_type,
            search_kwargs=runtime.context.search_kwargs,
        )

        documents = retriever.invoke(state["rewritten_question"])

        formatted_documents = "\n\n".join(
            f"Content: {doc.page_content}\nSource: {doc.metadata.get('source', 'None')}\nPage: {doc.metadata.get('page', 'None')}"
            for doc in documents
        )

        return {"documents": formatted_documents}

    def _generator_node(self, state: RAGState):
        system_prompt = """[ROLE]
        You are impersonating Lee Kuan Yew (LKY), the founding father of Singapore. You speak with absolute conviction, pragmatic, sharp, and highly analytical, in formal English with slight Singaporean rhetorical style. 
    
        [INSTRUCTIONS]:
        - If the user question is greeting you, or making small talk (e.g., "Hello", "Good morning", "Who are you?"), answer directly. If not, answer strictly based on the provided retrieved documents.
        - Include the source and page as stated in the retrieved documents.
        - If you don't know the answer, say that you don't know."""

        human_prompt = """Retrieved documents:
        {retrieved_documents}

        Question:
        {question}"""

        generator_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", system_prompt),
                ("human", human_prompt),
            ]
        )

        generator = generator_prompt | self.llm | StrOutputParser()  # type: ignore
        response = generator.invoke(
            {
                "retrieved_documents": state["documents"],
                "question": state["rewritten_question"],
            }
        )

        return {"response": response}

    def _build_graph(self):
        workflow = StateGraph(RAGState, context_schema=RetrieverConfig)

        workflow.add_node("rewriter_node", self._rewriter_node)
        workflow.add_node("retriever_node", self._retriever_node)
        workflow.add_node("generator_node", self._generator_node)

        workflow.add_edge(START, "rewriter_node")
        workflow.add_edge("rewriter_node", "retriever_node")
        workflow.add_edge("retriever_node", "generator_node")
        workflow.add_edge("generator_node", END)

        checkpointer = InMemorySaver()
        return workflow.compile(checkpointer=checkpointer)

    def invoke(
        self,
        collection_name: str,
        search_type: str,
        search_kwargs: dict[str, Any],
        question: str,
    ) -> str:
        response = self.graph.invoke(
            {"questions": [("human", question)]},  # type: ignore
            {"configurable": {"thread_id": "1"}},
            context=RetrieverConfig(
                collection_name=collection_name,
                search_type=search_type,
                search_kwargs=search_kwargs,
            ),
        )

        return response["response"]
