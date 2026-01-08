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

import json
import logging
import os

import requests
from flask import Flask, Response, jsonify, request

app = Flask(__name__)


# Define the URL of the model running on the compute node
compute_node_url = f"{os.environ['VLLM_API_URL']}/v1/chat/completions"


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s |  %(levelname)s | %(name)s : %(message)s",
    handlers=[logging.FileHandler(os.environ["VLLM_API_LOGS_PATH"])],
    force=True,
)

logger = logging.getLogger(__name__)


# curl -X GET http://localhost:7884/health
@app.route("/health", methods=["GET"])
def health_check():
    """
    Endpoint to check the health of the compute node by verifying the version endpoint.
    """
    version_url = f"{os.environ['VLLM_API_URL']}/version"

    try:
        # Make a GET request to the version endpoint of the compute node
        response = requests.get(version_url, timeout=5)

        # Check if the response is successful and contains valid JSON
        if response.status_code == 200:
            try:
                version_data = response.json()
                if "version" in version_data:
                    return jsonify(
                        {
                            "status": "healthy",
                            "version": version_data["version"],
                            "active": True,
                        }
                    ), 200
                else:
                    return jsonify(
                        {
                            "status": "unhealthy",
                            "error": "Version key missing in response",
                            "active": False,
                        }
                    ), 500
            except json.JSONDecodeError:
                return jsonify(
                    {"status": "unhealthy", "error": "Invalid JSON response"}
                ), 500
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
    """
    Chat endpoint that maintains conversation context using history.
    """
    # Get the JSON payload from the user
    payload = request.json

    # Convert to only have ["model", "messages", "stream"].
    final_payload = {
        k: payload[k] for k in ["model", "messages", "stream"] if k in payload
    }

    # Request to the compute node
    try:
        headers = {"Content-Type": "application/json"}
        response = requests.post(
            compute_node_url, headers=headers, json=final_payload, stream=True
        )

        if response.status_code == 200:

            def generate():
                response_text = ""
                for chunk in response.iter_lines(decode_unicode=True):
                    if chunk:
                        try:
                            data = json.loads(chunk.lstrip("data: "))
                            content = (
                                data.get("choices", [{}])[0]
                                .get("delta", {})
                                .get("content", "")
                            )
                            response_text += content
                            yield f"{content}"

                        except json.JSONDecodeError:
                            continue

                if content:
                    response_text += content
                    yield content

            return Response(generate(), content_type="text/plain")

        else:
            return jsonify(
                {"error": "Error from compute node", "details": response.text}
            ), 500

    except requests.exceptions.RequestException:
        return jsonify(
            {
                "error": "Communication error with compute node - Model is nos available",
                "details": "The model is not available!",
            }
        ), 500


if __name__ == "__main__":
    # Run the API on the login node (listen on all interfaces)
    app.run(host="0.0.0.0", port=int(os.environ["MODEL_API_PORT"]))
