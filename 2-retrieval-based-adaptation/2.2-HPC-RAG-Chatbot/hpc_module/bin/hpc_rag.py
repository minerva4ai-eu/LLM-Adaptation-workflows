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


import os

import requests
from prompt_toolkit import PromptSession
from prompt_toolkit.completion import PathCompleter
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.styles import Style

MODELS_DIR = "/gpfs/scratch/bsc99/ehpc120/models_registry/"
MODEL_NAME = "Llama-3.3-70B-Instruct"
RAG_LOGIN_API_PORT = 7780
LLAMA_LOGIN_API_PORT = 7781

# File to store user's conversation
HISTORY_FILE_PATH = os.path.expanduser("~/.hpc_rag_history")

# Define the API endpoint for the chatbot
API_MAPPING = {
    "HPC-RAG": {
        "port": RAG_LOGIN_API_PORT,
        "model_path": os.path.join(MODELS_DIR, MODEL_NAME),
        "display": "HPC-RAG (Text2Text)",
    },
    "Llama-3.3-70B-Instruct": {
        "port": LLAMA_LOGIN_API_PORT,
        "model_path": os.path.join(MODELS_DIR, MODEL_NAME),
        "display": "Llama-3.3-70B-Instruct (Text2Text)",
    },
}


class bcolors:
    HEADER = "\033[95m"
    OKBLUE = "\033[94m"
    OKCYAN = "\033[96m"
    OKGREEN = "\033[92m"
    WARNING = "\033[93m"
    FAIL = "\033[91m"
    ENDC = "\033[0m"
    BOLD = "\033[1m"
    UNDERLINE = "\033[4m"


KNOWLEDGE_SUPPORT_WARNING = f"""{bcolors.WARNING}{bcolors.BOLD}⚠ WARNING: Responsible Use Advisory ⚠{bcolors.ENDC}

This chat application leverages {bcolors.OKCYAN}LLMs (Large Language Model){bcolors.ENDC} with {bcolors.OKGREEN}RAG (Retrieval-Augmented Generation){bcolors.ENDC} to enhance responses. 
HPC-RAG chatbot is an experimental effort of the BSC Operations Support team to answer questions related to the 
publicly available user documentation provided at https://www.bsc.es/supportkc.

{bcolors.FAIL}⚠ Possible Hallucinations:{bcolors.ENDC}
The model may generate incorrect, misleading, or fabricated information. Always verify critical details from reliable sources before taking action.

{bcolors.FAIL}⚠ Ethical & Responsible Use:{bcolors.ENDC}
Do not use this tool for medical, legal, financial, or safety-critical decisions. Be mindful of biases and unintended consequences.

{bcolors.FAIL}⚠ Data Privacy:{bcolors.ENDC}
User interactions may be logged and stored for the purpose of analyzing usage trends, identifying frequently accessed topics, and improving the performance and accuracy of the models used. No personal data will be used beyond this scope.

{bcolors.WARNING}Use this application responsibly and with critical thinking!{bcolors.ENDC}

{bcolors.OKGREEN}Enter your question or code (Press Ctrl+Alt+Enter or Alt+Enter to submit — on macOS use Ctrl+O)!{bcolors.ENDC}

"""


def get_session_id():
    sid = os.getsid(os.getpid())  # Session ID of the current process
    return sid


CONVERSATIONS_HISTORY = {}
SESSION_ID = get_session_id()


# Function to check the health of models
def check_model_health():
    health_status = {}
    for model, details in API_MAPPING.items():
        try:
            response = requests.get(
                f"http://localhost:{details['port']}/health", timeout=5
            )
            if response.status_code == 200:
                health_status[model] = True  # Healthy
            else:
                health_status[model] = False  # Unhealthy
        except requests.exceptions.RequestException:
            health_status[model] = False  # Unhealthy
    return health_status


# Create key bindings
bindings = KeyBindings()


# Define Ctrl+Enter (Ctrl+M) to submit input (Linux)
# Define Ctrl+P to submit input (macOS)
@bindings.add("c-m")
@bindings.add("c-p")
def _(event):
    event.app.exit(result=event.app.current_buffer.text)


# Prevent Enter from submitting (we just want to move to the next line)
@bindings.add("enter")
def _(event):
    event.app.current_buffer.insert_text(
        "\n"
    )  # Inserts a newline instead of submitting


def get_multiline_input(
    history_path: str = HISTORY_FILE_PATH, input_text: str = "User > "
):
    style = Style.from_dict(
        {
            "prompt": "ansicyan bold",
            "input": "ansigreen",
        }
    )

    session = PromptSession(
        key_bindings=bindings,
        style=style,
        history=FileHistory(history_path),
        completer=PathCompleter(expanduser=True),
        complete_while_typing=True,
        multiline=True,
    )

    return session.prompt(f"{input_text}")


CHAT_EXIT_COMMANDS = ["exit", "quit", "exit()", "quit()", "logout", "bye"]


def chat_text2text(
    API_URL: str = None,
    selected_model: str = None,
    selected_model_path: str = None,
):
    # Load the history from previous commands (optional)
    # readline.set_history_length(100)  # Limit history to the last 100 commands
    llista_history = list()

    print(
        f"\nWelcome to the interactive {selected_model} Chatbot! Type 'exit' to end the session.\n\n"
    )

    # Print WARNING
    print(KNOWLEDGE_SUPPORT_WARNING)

    # history = InMemoryHistory()
    history_path = os.path.join(HISTORY_FILE_PATH)
    first_iteration_of_the_session = True
    CONVERSATIONS_HISTORY[SESSION_ID] = []

    try:
        while True:
            try:
                # Get the user input
                # print("\033[96mUser > \033[0m", end="", flush=True)
                user_message = get_multiline_input(
                    history_path=history_path
                )  # read_input()

                if user_message.strip().lower() in CHAT_EXIT_COMMANDS:
                    print("Ending the chat. Goodbye!")
                    break
                elif user_message.strip() == "":
                    print("The line is empty, please type your input!")
                    continue

                # Add the message to readline history
                # readline.add_history(user_message)
                llista_history.append(user_message)

                # Add user message to the conversation history
                CONVERSATIONS_HISTORY[SESSION_ID].append(
                    {"role": "user", "content": user_message}
                )

                headers = {
                    "Content-Type": "application/json",
                }

                payload = {
                    "model": selected_model_path,  # Use the model_path from the API_MAPPING
                    "messages": CONVERSATIONS_HISTORY[SESSION_ID],
                    "stream": True,
                    "session": first_iteration_of_the_session,
                    "session_id": SESSION_ID,
                }

                if "HPC-RAG" in selected_model:
                    message = CONVERSATIONS_HISTORY[SESSION_ID][-1]["content"]
                    historyRAG = []
                    if len(CONVERSATIONS_HISTORY[SESSION_ID]) > 1:
                        historyRAG = CONVERSATIONS_HISTORY[SESSION_ID][:-1]

                    payload = {
                        "model": selected_model,
                        "message": message,
                        "chat_history": historyRAG,
                        "session": first_iteration_of_the_session,
                        "session_id": SESSION_ID,
                    }

                if first_iteration_of_the_session:
                    first_iteration_of_the_session = False

                # Send the request to the chatbot API
                print("\033[93mAssistant > \033[0m", end="", flush=True)
                try:
                    response = requests.post(
                        API_URL, json=payload, headers=headers, stream=True
                    )
                    if response.status_code == 200:
                        assistant_response = ""

                        # Stream response chunks as they arrive
                        for chunk in response.iter_content(
                            chunk_size=2048, decode_unicode=True
                        ):
                            if chunk:
                                try:
                                    chunk = chunk.encode("latin1").decode("utf-8")
                                    print(f"{chunk}", end="", flush=True)
                                    assistant_response += chunk
                                except Exception as e:
                                    print(f"Error parsing chunk: {e}")

                        print("\n")

                        # Add assistant response to conversation history
                        CONVERSATIONS_HISTORY[SESSION_ID].append(
                            {"role": "assistant", "content": assistant_response}
                        )

                    else:
                        if (
                            response.status_code == 500
                            and "error" in response.text
                            and "Calculated available context size" in response.text
                        ):
                            CONVERSATIONS_HISTORY[SESSION_ID] = CONVERSATIONS_HISTORY[
                                SESSION_ID
                            ][:-1]
                            print(
                                "Unable to process request: input exceeds maximum allowed characters. Please upload a shorter message! \n"
                            )
                        else:
                            print(f"Error: {response.status_code} - {response.text}")

                except requests.exceptions.RequestException as e:
                    print(f"Error communicating with the ChatBot API: {e}")

            except (EOFError, KeyboardInterrupt):
                print(f"\n{bcolors.WARNING}Ending the chatbot. Goodbye!{bcolors.ENDC}")
                break

    except (EOFError, KeyboardInterrupt):
        print(f"\n{bcolors.WARNING}Ending the chatbot. Goodbye!{bcolors.ENDC}")
        exit(0)


# Function to start an interactive chat
def start_chat():
    # Check the health of the models
    health_status = check_model_health()

    # Display only healthy models for selection
    healthy_models = {
        **{
            model: details
            for model, details in API_MAPPING.items()
            if health_status.get(model)
        },  # Text Models
    }

    if not healthy_models:
        print("No healthy models are available at the moment. Please try again later.")
        return

    print(
        "Welcome to the interactive Chatbot! Choose one of the available healthy models:"
    )
    for idx, model in enumerate(healthy_models.keys()):
        print(f"\t{idx}: {healthy_models[model]['display']}")

    # Prompt user to select a healthy model
    while True:
        selected_model = ""
        try:
            model_choice = int(input("Select a model by entering the number: "))
            if model_choice in range(len(healthy_models)):
                selected_model = list(healthy_models.keys())[model_choice]
                break
            else:
                print("Invalid choice. Please try again.")
        except ValueError:
            print("Please enter a valid number.")
        except (EOFError, KeyboardInterrupt):
            print(
                f"\n\n{bcolors.WARNING}Selection cancelled by user. Ending the chatbot. Goodbye!{bcolors.ENDC}"
            )
            exit(0)

        if not selected_model:
            print(
                f"\n\n{bcolors.WARNING}No model selected. Ending the chatbot. Goodbye!{bcolors.ENDC}"
            )
            exit(0)

    # Map selection to model and retrieve the port and model_path
    # selected_model = list(API_MAPPING.keys())[model_choice]
    selected_port = API_MAPPING[selected_model]["port"]
    selected_model_path = API_MAPPING[selected_model]["model_path"]
    API_URL = f"http://localhost:{selected_port}/chat"

    print(f"You selected: {selected_model}\n")

    chat_text2text(
        API_URL=API_URL,
        selected_model=selected_model,
        selected_model_path=selected_model_path,
    )


if __name__ == "__main__":
    start_chat()
