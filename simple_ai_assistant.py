# Standard library imports
import os
import re

# Third-party imports
from openai import OpenAI, OpenAIError
from dotenv import load_dotenv
from types import SimpleNamespace

# Local imports
from tools import TOOLS, run_tool
from utilities.utilities import log
from memory import list_chats, load_chat, save_chat
from policy import (
    PROVIDER_ERROR,
    answer_question,
    complete_with,
    default_knowledge_base,
    format_answer,
    is_follow_up,
    is_policy_question,
    lookup_policy_fact,
    policy_text,
)



load_dotenv()
MAX_STEP=5

print("Starting AI assistant. Ask a general or company policy question.", flush=True)

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY"),
    timeout=15,
    max_retries=0,
)

SYSTEM_MESSAGE = {
    "role": "system",
    "content": (
        "Answer general questions and use the time and weather tools when needed. "
        "For internal company questions, ask the user to prefix the question with /policy."
    ),
}

messages = [SYSTEM_MESSAGE]
chat_file_path = None   # None means a new chat that is not saved yet

def stream_chat(history):
    stream = client.chat.completions.create(
            model=os.getenv("MODEL"),
            messages=history,
            tools=[tool for tool in TOOLS if tool["function"]["name"] != "search_knowledge_base"],
            stream=True,
        )

    full_response = ""
    calls = {}
    label_printed = False

    #Streaming started
    with stream:
        for chunk in stream:
            if not chunk.choices:
                continue

            delta = chunk.choices[0].delta

            #1. Content Streaming : Do we have message (content) from the LLM
            if delta.content:
                if not label_printed:
                    print("🤖 Assistant: ", end="", flush=True)
                    label_printed = True
                print(delta.content, end="", flush=True)
                full_response += delta.content

            #2. Tool Calls
            for tc in (delta.tool_calls or []):
                obj = calls.setdefault(
                    tc.index,
                    SimpleNamespace(id=None, function=SimpleNamespace(name="", arguments="")),
                )
                if tc.id:
                    obj.id = tc.id
                if tc.function and tc.function.name:
                    obj.function.name += tc.function.name
                if tc.function and tc.function.arguments:
                    obj.function.arguments += tc.function.arguments

    if label_printed:
        print()  # Move to the next line after the assistant's response

    calls_list = []
    for key in sorted(calls):
        calls_list.append(calls[key])
    
    return full_response, calls_list


def build_tool_calls_payload(tool_calls):
    """
    Converts our collected tool calls into the dict format
    that the API expects inside an assistant message.
    """

    payload = []
    for tool_call in tool_calls:
        tool_call_dict = {
            "id": tool_call.id,
            "type": "function",
            "function": {
                "name": tool_call.function.name,
                "arguments": tool_call.function.arguments,
            },
        }
        payload.append(tool_call_dict)

    return payload

# Print the saved chats as a numbered list
def show_chats(chats):
    chat_number = 1
    for chat in chats:
        title = chat["title"]
        count = chat["count"]
        updated = chat["updated"]

        print(f"{chat_number}. {title} - {count} messages (Last updated: {updated})")
        chat_number += 1

# Before starting the chat, offer the user to resume the last message
existing_chats = list_chats()

if existing_chats:
    last_chat = existing_chats[0]
    answer = input(f"Continue your last chat \"{last_chat['title']}\"? (y/n): ")

    if answer == "y":
        data = load_chat(last_chat["path"])
        if data is not None:
            messages = [SYSTEM_MESSAGE] + data["messages"]
            chat_file_path = last_chat["path"]
            print(f"Resumed: {last_chat['title']} ({len(data['messages'])} messages)")


while True:

    user_input = input("\n🙎‍♂️ Bashir: ").strip()

    if user_input.lower() in ["exit", "bye", "goodbye", "quit"]:
        print("Assistant: It was nice talking to you 😍, Bye!")
        break

    command = user_input.strip().lower()

    if not user_input:
        continue

    if command == "/new":
        messages = [SYSTEM_MESSAGE]
        chat_file_path = None
        print("Started a new chat. The old one is still saved.")
        continue

    if command == "/chats":
        chats = list_chats()
        if chats:
            show_chats(chats)
        else:
            print("No saved chats yet.")
        continue

    if command == "/resume":
        chats = list_chats()
        if not chats:
            print("No chats to resume.")
            continue

        show_chats(chats)
        choice = input("Enter the Chat number to resume (Press Enter to cancel): ")
        choice = choice.strip()

        if not choice:
            continue

        if not choice.isdigit() or not (1 <= int(choice) <= len(chats)):
            print("Cancelled. Invalid Choice.")
            continue

        picked_chat = chats[int(choice) - 1]
        data = load_chat(picked_chat["path"])
        if data is None:
            print("That chat could not be loaded.")
            continue

        messages = [SYSTEM_MESSAGE] + data["messages"]
        chat_file_path = picked_chat["path"]
        print(f"Resumed: {picked_chat['title']} ({len(data['messages'])} messages)")
        continue

    if command in {"/general", "/policy"}:
        print(f"Usage: {command} <question>")
        continue

    general_text = user_input[9:].lstrip() if command.startswith("/general ") else user_input
    greeting = re.fullmatch(
        r"(?:(?:hi|hey|hello)[\s,!.]*|(?:(?:hi|hey|hello)[\s,!.]+)?how (?:are you|are you doing|is it going)[\s,?!.]*)",
        general_text,
        re.IGNORECASE,
    )
    previous_user = next(
        (message["content"] for message in reversed(messages) if message["role"] == "user"),
        "",
    )
    previous_policy = policy_text(previous_user) if is_policy_question(previous_user) else None
    policy_question = is_policy_question(user_input) or (
        previous_policy and not command.startswith("/general ") and is_follow_up(user_input)
    )

    if greeting or policy_question:
        if greeting:
            reply = "Hi! I’m doing well, thanks for asking. How can I help?"
        else:
            question = policy_text(user_input)
            try:
                evidence = lookup_policy_fact(question)
                if not evidence:
                    print("Checking the company knowledge base…", flush=True)
                    evidence = answer_question(
                        question,
                        lambda query: default_knowledge_base().search(query),
                        lambda instruction, data: complete_with(client, instruction, data),
                        previous_policy,
                    )
                reply = format_answer(evidence)
            except KeyboardInterrupt:
                print("\nRequest cancelled.")
                continue
            except (OpenAIError, OSError, ValueError) as error:
                log(f"Policy request failed: {type(error).__name__}")
                print("🤖 Assistant: " + PROVIDER_ERROR)
                continue

        print("🤖 Assistant: " + reply)
        messages.extend([
            {"role": "user", "content": user_input},
            {"role": "assistant", "content": reply},
        ])
        chat_file_path = save_chat(chat_file_path, messages[1:])
        continue

    turn_start = len(messages)
    messages.append({"role": "user", "content": user_input})

    # Chain tool calls
    for step in range(MAX_STEP):

        try:
            history = messages[:-1] + [{"role": "user", "content": general_text}] if step == 0 else messages
            full_response, tool_calls = stream_chat(history)
        except KeyboardInterrupt:
            del messages[turn_start:]
            print("\nRequest cancelled.")
            break
        except OpenAIError as error:
            del messages[turn_start:]
            log(f"Chat request failed: {type(error).__name__}")
            print("\n🤖 Assistant: The chat service did not respond. Check your model server and try again.")
            break

        # No more tool calls: final answer
        if not tool_calls:
            break

        log(f"Step {step+1}: model requested {len(tool_calls)} tool call(s)")

        # Preserve assistant tool-call message
        messages.append({
            "role": "assistant",
            "content": full_response,
            "tool_calls": build_tool_calls_payload(tool_calls)
        })

        for tool_call in tool_calls:
            result = run_tool(tool_call)
            messages.append({
                "role": "tool",
                "tool_call_id" : tool_call.id,
                "content" : str(result),
            })

    else:
        fallback = "Sorry, I could not finish answer in given limit"
        messages.append({
            "role": "assistant",
            "content": fallback
        })
        print("🤖 Assistant: " + fallback)
        continue

    if len(messages) == turn_start:
        continue

    # Display final answer
    messages.append({
            "role": "assistant",
            "content": full_response
    })
    chat_file_path = save_chat(chat_file_path, messages[1:])

