from dotenv import load_dotenv
load_dotenv()
from groq import Groq
from langgraph.graph import StateGraph, END
from typing import TypedDict
from prompts import SUMMARY_PROMPT, QUESTIONS_PROMPT, KEYWORDS_PROMPT
import os
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

class State(TypedDict):
    text: str
    summary: str
    questions: str
    keywords: str
    improvement: str

# Node 1: просто принимает текст
def process_text(state):
    return {"text": state["text"]}

# Node 2: summary
def generate_summary(state):
    prompt = SUMMARY_PROMPT.format(text=state["text"])
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
    )
    return {"summary": response.choices[0].message.content}

# Node 3: questions
def generate_questions(state):
    prompt = QUESTIONS_PROMPT.format(summary=state["summary"])
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
    )
    return {"questions": response.choices[0].message.content}

# Node 4: keywords + improvement
def generate_keywords(state):
    prompt = KEYWORDS_PROMPT.format(text=state["text"])
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
    )
    result = response.choices[0].message.content
    return {"keywords": result, "improvement": result}

# граф
graph = StateGraph(State)
graph.add_node("process_text", process_text)
graph.add_node("generate_summary", generate_summary)
graph.add_node("generate_questions", generate_questions)
graph.add_node("generate_keywords", generate_keywords)

graph.set_entry_point("process_text")
graph.add_edge("process_text", "generate_summary")
graph.add_edge("generate_summary", "generate_questions")
graph.add_edge("generate_questions", "generate_keywords")
graph.add_edge("generate_keywords", END)

app = graph.compile()

# Запуск
if __name__ == "__main__":
    input_text = "Artificial Intelligence is transforming the world by automating tasks and improving decision-making."
    result = app.invoke({"text": input_text})

    print("=== SUMMARY ===")
    print(result["summary"])
    print("\n=== QUESTIONS ===")
    print(result["questions"])
    print("\n=== KEYWORDS & IMPROVEMENT ===")
    print(result["keywords"])