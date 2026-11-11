from datetime import datetime
import json
import requests

from rag import search
from utilities.utilities import log

def get_current_time() :
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def get_city_weather(city="Delhi"):
    url = f"https://wttr.in/{city}?format=3"
    res = requests.get(url, timeout=10)
    print(f"Weather API response: {res.text}", flush=True)
    res.raise_for_status()
    return res.text

def get_user_city():
    return "Delhi"

def search_knowledge_base(query):
    result = search(query, top_k=3)
    if not result:
        return "No relevant information found in the knowledge base."
    
    blocks = []
 
    for r in result:
        log(f"   ↳{r['score']:.2f}, Source: {r['source']}, Size: {r['size']} characters")
        log(f"   ↳{r['text']}")
        
        filename = r['source']
        chunk_id = r['chunk_id']
        text = r['text']

        header = f"Source: {filename}, Chunk ID: {chunk_id}\n"
        block = f"{header}\n{text}"
        blocks.append(block)

    return "\n\n".join(blocks)


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Return current date and time in formatted string",
            "parameters": {"type": "object", "properties": {}},
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_user_city",
            "description": "Return current city of user or when user ask for my home, my location etc.",
            "parameters": {"type": "object", "properties": {}},
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_city_weather",
            "description": "Return the current weather of given city",
            "parameters": {
                "type": "object", 
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "City to get the weather for"
                    }
                },
                "required": ["city"]
            },
        }
    },
    {
            "type": "function",
            "function": {
                "name": "search_knowledge_base",
                "description": "Searches the Zorvex Technologies company knowledge base: leave, medical, HR, hiring, tech, incident "
                "reports and travel expense policies. Use it for any question about company policies or documents. "
                "Returns the most relevant passages with their source.",
                "parameters": {
                    "type": "object", 
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "The user's question, rewritten as a short, self-contained search query."
                        }
                    },
                    "required": ["query"]
                },
            }
        }
]

FUNCTION_NAME_TO_FUNCTION_MAP = {
    "get_current_time": get_current_time,
    "get_city_weather": get_city_weather,
    "get_user_city": get_user_city,
    "search_knowledge_base": search_knowledge_base
}

def run_tool(tool_call):
    func_name = tool_call.function.name
    func_args = {}
    try:
        func_args = json.loads(tool_call.function.arguments or "{}")
        log(f"Calling tool: {func_name} with args: {func_args}")
        fn = FUNCTION_NAME_TO_FUNCTION_MAP.get(func_name)
        result = fn(**func_args)
        return result
    except Exception as e:
            result = f"Error while calling {func_name} function : {str(e)}"
            log(f"   ↳{result}")
            return result