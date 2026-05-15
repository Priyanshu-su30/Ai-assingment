from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from agent.orchestrator import run as run_agent

load_dotenv()

app = FastAPI(title="SHL Assessment Recommender")


class Message(BaseModel):
    role: str = Field(..., description='Must be "user" or "assistant"')
    content: str


class ChatRequest(BaseModel):
    messages: list[Message]


class Recommendation(BaseModel):
    name: str
    url: str
    test_type: str


class ChatResponse(BaseModel):
    reply: str
    recommendations: list[Recommendation] = []
    end_of_conversation: bool = False


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    if not request.messages:
        raise HTTPException(status_code=400, detail="messages cannot be empty")

    messages = [m.model_dump() for m in request.messages]

    for m in messages:
        if m["role"] not in ("user", "assistant"):
            raise HTTPException(status_code=400, detail=f"Invalid role: {m['role']}")

    result = run_agent(messages)
    return ChatResponse(**result)
