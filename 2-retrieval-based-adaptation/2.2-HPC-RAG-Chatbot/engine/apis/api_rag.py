# This file is part of HPC-RAG software package
# Copyright (C) by the BSC-Support Team, see www.bsc.es
# 
# HPC-RAG is free software: you can redistribute it and/or
# modify it under the terms of the GNU General Public License
# as published by the Free Software Foundation; either version 3
# of the License, or (at your option) any later version.
# 
# HPC-RAG is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
# 
# You should have received a copy of the GNU General Public License
# along with HPC-RAG. If not, see <http://www.gnu.org/licenses/>.

import logging
import os
from typing import TYPE_CHECKING

import requests
import torch
from flask import Flask, Response, jsonify, request
from llama_index.core.chat_engine.types import (
    ChatMode,
)
from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.core.postprocessor import (
    SentenceTransformerRerank,
    SimilarityPostprocessor,
)
from llama_index.core.prompts import PromptTemplate
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.settings import Settings
from llama_index.core.vector_stores.types import VectorStoreQueryMode
from llama_index.llms.openai_like.base import OpenAILike

from config.config import get_config as rag_config
from config.vllm import get_config as vllm_config
from engine.indexing.backend import get_index
from engine.modules.chat import CustomChatEngine
from engine.modules.node_processing import CustomNodePostprocessor
from engine.prompts.llama_3 import CONTEXT_PROMPT, REFINE_CONTEXT_PROMPT, SYSTEM
from vdb.weaviate_client import check_healthy as vdb_healthy

if TYPE_CHECKING:
    pass


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s |  %(levelname)s | %(name)s : %(message)s",
    handlers=[logging.FileHandler(os.environ["RAG_API_LOGS_PATH"])],
    force=True,
)

logger = logging.getLogger(__name__)

RETRIEVER_TOP = 10
RERANKER_TOP = 3
CHAT_HISTORY_LEN = 10
SIMILARITY_THRESHOLD = 0.85

DB_DOCS_INDEX_NAME = "DocumentationPage_Index"
PREVIOUS_CONTEXT = []

device: str = "cpu"
use_async: bool = False
use_streaming: bool = True

if torch.cuda.is_available():
    device = "cuda:0"


index = get_index(index_name=DB_DOCS_INDEX_NAME, streaming=use_streaming, device=device)
retriever = VectorIndexRetriever(
    index=index,
    similarity_top_k=RETRIEVER_TOP,
    device=device,
    vector_store_query_mode=VectorStoreQueryMode.SEMANTIC_HYBRID,
    use_async=use_async,
)


llm = OpenAILike(
    model=vllm_config().model_path,
    api_base=vllm_config().url.rstrip("/") + "/v1",
    api_key="fake",
    temperature=0.8,
    max_tokens=500,
    streaming=True,
)
Settings.llm = llm

roles = {
    "system": MessageRole.SYSTEM,
    "user": MessageRole.USER,
    "assistant": MessageRole.ASSISTANT,
}

reranker = SentenceTransformerRerank(
    model=rag_config().hf_reranker_path,
    top_n=RERANKER_TOP,
    device=device,
    keep_retrieval_score=True,
)

similarity_cutoff = SimilarityPostprocessor(similarity_cutoff=SIMILARITY_THRESHOLD)
chat_engine: CustomChatEngine = CustomChatEngine.from_defaults(
    retriever=retriever,
    node_postprocessors=[
        similarity_cutoff,
        reranker,
        CustomNodePostprocessor(),
    ],
    verbose=True,
    chat_mode=ChatMode.CONTEXT,
    system_prompt=SYSTEM,
    context_template=PromptTemplate(CONTEXT_PROMPT),
    context_refine_template=PromptTemplate(REFINE_CONTEXT_PROMPT),
    streaming=True,
    use_async=use_async,
    on_empty_context="No context was found related to your query. Try again, by rephrasing or asking for something different!",
)

app = Flask(__name__)


@app.route("/health", methods=["GET"])
def health_check():
    """
    Endpoint to check the health of the compute node by verifying the version endpoint.
    """
    vllm_health_url = vllm_config().url.rstrip("/") + "/health"

    try:
        # Make a GET request to the version endpoint of the compute node
        response = requests.get(vllm_health_url, timeout=5)

        # Check if the response is successful and contains valid JSON
        if response.status_code == 200 and vdb_healthy():
            return jsonify(
                {
                    "status": "healthy",
                    "version": "version-skipped",
                    "active": True,
                }
            ), 200

        else:
            return jsonify(
                {
                    "status": "unhealthy",
                    "error": f"Failed with status code {response.status_code}",
                }
            ), 500

    except requests.exceptions.RequestException as e:
        # Handle errors like timeouts or connection issues
        return jsonify({"status": "unhealthy", "error": str(e)}), 500


@app.route("/chat", methods=["POST"])
def chat():
    global PREVIOUS_CONTEXT
    try:
        req_data = request.get_json()

        logger.info(
            "API chat - Request received for session id %s", req_data["session_id"]
        )

        # Define the Chat History
        chat_history = [
            ChatMessage(content=m["content"], role=roles[m["role"]])
            for m in req_data["chat_history"]
        ]

        logger.info("API chat - Send request")

        first_iteration_of_the_session = req_data["session"]

        # Run the chat engine to get the response of the input user message.
        response = chat_engine.stream_chat(
            req_data["message"], chat_history[-CHAT_HISTORY_LEN:], PREVIOUS_CONTEXT
        )

        PREVIOUS_CONTEXT = response.source_nodes

        logger.info("API chat - Request sent succesfully and Response received")

        def generate():
            response_text = ""
            for token in response.response_gen:
                response_text += token
                yield token

        return Response(generate(), content_type="text/plain")
    except Exception as e:
        import traceback

        logger.error("Unhandled error in /chat: %s", traceback.format_exc())
        print("Unhandled error in /chat: ", traceback.format_exc())

        return jsonify(
            {
                "error": str(e),
                "details": "Contact Operations Support for details!",
            }
        ), 500


@app.route("/qna_eval", methods=["POST"])
def qna_eval():
    try:
        req_data = request.get_json()

        message = req_data["message"]
        chat_history = req_data["chat_history"]
        # Define the roles
        roles = {
            "system": MessageRole.SYSTEM,
            "user": MessageRole.USER,
            "assistant": MessageRole.ASSISTANT,
        }

        # Define the Chat History
        chat_history = [
            ChatMessage(content=m["content"], role=roles[m["role"]])
            for m in chat_history
        ]

        # Run the chat engine to get the response of the input user message.
        response = chat_engine.stream_chat(
            message,
            chat_history,
        )

        logger.info("length response.source_nodes: %s", len(response.source_nodes))
        logger.info("")

        logger.info("Generating...")

        response_text = ""
        for token in response.response_gen:
            response_text += token

        return jsonify(
            {
                "response": response_text,
                "prompt": chat_engine.get_qa_prompt(
                    chat_history=chat_history,
                    nodes=response.source_nodes,
                    query=message,
                ),
            },
            200,
        )
    except Exception as e:
        import traceback

        logger.error("Unhandled error in /qna_eval: %s", traceback.format_exc())
        return jsonify(
            {
                "error": str(e),
                "details": "Contact Operations Support for details!",
            }
        ), 500


if __name__ == "__main__":
    # Run the API on the login node (listen on all interfaces)
    app.run(host="0.0.0.0", port=int(os.environ["RAG_API_PORT"]))
