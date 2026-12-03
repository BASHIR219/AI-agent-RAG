import os
import json
from dotenv import load_dotenv
from datetime import datetime

load_dotenv()

CHAT_FOLDER = os.getenv("CHAT_FOLDER")

# Save a chat. path=None means a brand new chat, so we create a file name.
# Returns the path of the chat file

def save_chat(path, messages):
    if path is None:
        fileName = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        path = os.path.join(CHAT_FOLDER, f"{fileName}.json")

    data = {
        "title": messages[0]["content"][:40] + "...",
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "messages": messages
    }

    # Write to a temporary file first, then replace the real file in one step
    tmp_path = path + ".tmp"

    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    os.replace(tmp_path, path)
    
    return path