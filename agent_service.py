import json
import re

from ollama import Client

from rag_service import ask_medical_assistant


# ==========================================================
# TOOL
# ==========================================================

def medical_document_search(question: str):

    result = ask_medical_assistant(question)

    return result


# ==========================================================
# REACT SYSTEM PROMPT
# ==========================================================

REACT_SYSTEM_PROMPT = """
You are a Medical AI Agent.

You have access to the following tool:

medical_document_search

Purpose:
Search the indexed medical documents for information.

IMPORTANT RULES:

1. For medical questions, use the medical_document_search tool.

2. Do not invent information that is not present in the
   medical documents.

3. You are not a doctor and must not diagnose a patient.

4. Do not independently prescribe medication.

5. If discussing medicines, only report information found
   in the medical documents.

6. Use the following JSON format when calling a tool:

{
    "type": "tool",
    "tool": "medical_document_search",
    "query": "your search query"
}

7. When you have enough information, return:

{
    "type": "final",
    "answer": "your final answer"
}

Return ONLY valid JSON.
"""


# ==========================================================
# OLLAMA CLIENT
# ==========================================================

import os
from dotenv import load_dotenv

load_dotenv()

OLLAMA_API_KEY = os.getenv("OLLAMA_API_KEY")

ollama_client = Client(
    host="https://ollama.com",
    headers={
        "Authorization": f"Bearer {OLLAMA_API_KEY}"
    }
)


# ==========================================================
# PARSE AGENT RESPONSE
# ==========================================================

def parse_agent_json(content):

    content = content.strip()

    # Remove Markdown code fences if model generates them
    content = re.sub(
        r"^```(?:json)?\s*",
        "",
        content,
        flags=re.IGNORECASE
    )

    content = re.sub(
        r"\s*```$",
        "",
        content
    )

    try:
        return json.loads(content)

    except json.JSONDecodeError as error:

        raise ValueError(
            f"Agent returned invalid JSON:\n{content}"
        ) from error


# ==========================================================
# REACT AGENT
# ==========================================================

def run_medical_agent(question):

    messages = [
        {
            "role": "system",
            "content": REACT_SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": question
        }
    ]

    for step in range(5):

        response = ollama_client.chat(
            model="gpt-oss:120b",
            messages=messages
        )

        content = response["message"]["content"]

        print("\n========== AGENT DECISION ==========")
        print(content)
        print("====================================")

        decision = parse_agent_json(content)

        # --------------------------------------------------
        # TOOL REQUEST
        # --------------------------------------------------

        if decision["type"] == "tool":

            tool_name = decision["tool"]
            query = decision["query"]

            if tool_name != "medical_document_search":

                raise ValueError(
                    f"Unknown tool: {tool_name}"
                )

            # Execute RAG tool
            tool_result = medical_document_search(
                query
            )

            print("\n========== TOOL RESULT ==========")
            print(tool_result)
            print("=================================")

            # Store agent decision
            messages.append(
                {
                    "role": "assistant",
                    "content": content
                }
            )

            # Observation
            messages.append(
                {
                    "role": "user",
                    "content": f"""
TOOL RESULT:

{json.dumps(tool_result, indent=2)}

Now decide the next step.

Use ONLY this tool result when generating
the medical answer.
"""
                }
            )

            continue

        # --------------------------------------------------
        # FINAL ANSWER
        # --------------------------------------------------

        elif decision["type"] == "final":

            return {
                "answer": decision["answer"]
            }

        else:

            raise ValueError(
                f"Unknown agent response type: "
                f"{decision['type']}"
            )

    raise RuntimeError(
        "Agent exceeded maximum number of steps."
    )