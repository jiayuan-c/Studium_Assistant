import os, json, requests
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(api_key=os.getenv("DEEPSEEK_API_KEY"), base_url="https://api.deepseek.com")
API = "http://localhost:8000"

# ---- Tool implementations: call the FastAPI endpoints ----
def t_semantic_search(query, k=6):
    return requests.post(f"{API}/semantic_search", json={"query": query, "k": k}).json()

def t_build_plan(track, preferred=None, start="WiSe", num_semesters=4):
    return requests.post(f"{API}/build_plan",
        json={"track": track, "preferred": preferred,
              "start": start, "num_semesters": num_semesters}).json()

IMPL = {"semantic_search": t_semantic_search, "build_plan": t_build_plan}

# ---- Tool specs the agent sees ----
TOOLS = [
  {"type": "function", "function": {
     "name": "semantic_search",
     "description": "Rank elective modules by relevance to the student's interests.",
     "parameters": {"type": "object",
        "properties": {"query": {"type": "string"}, "k": {"type": "integer"}},
        "required": ["query"]}}},
  {"type": "function", "function": {
     "name": "build_plan",
     "description": "Build a guaranteed-valid semester plan. preferred=elective codes to prioritise.",
     "parameters": {"type": "object",
        "properties": {
           "track": {"type": "string", "enum": [
               "Machine Learning", "Biostatistics",
               "Social Statistics and Social Data Science",
               "Econometrics", "Methodology and Modelling"]},
           "preferred": {"type": "array", "items": {"type": "string"}}},
        "required": ["track"]}}},
]

SYSTEM = ("You are a study planner for the M.Sc. Statistics and Data Science. "
          "From the student's interests, infer ONE specialization track, call semantic_search "
          "to find relevant electives, then call build_plan with that track and the found codes "
          "as `preferred`. Finally explain the semester plan in plain language, noting tradeoffs.")

def chat(user_msg):
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": user_msg}]
    for _ in range(6):                       # at most 6 tool-call rounds (loop safety, D19)
        resp = client.chat.completions.create(
            model="deepseek-chat", temperature=0, tools=TOOLS, messages=messages)
        msg = resp.choices[0].message
        messages.append(msg)
        if not msg.tool_calls:               # no more tool calls → this is the final answer
            return msg.content
        for tc in msg.tool_calls:            # implement each tool that agent asks
            args = json.loads(tc.function.arguments)
            result = IMPL[tc.function.name](**args)
            print(f"  [tool] {tc.function.name}({args})")
            messages.append({"role": "tool", "tool_call_id": tc.id,
                             "content": json.dumps(result)})
    return "(stopped after max tool rounds)"

if __name__ == "__main__":
    q = "I'm into machine learning and causal inference. Plan my master's."
    print("STUDENT:", q, "\n")
    print("PLANNER:\n", chat(q))
