

from __future__ import annotations

from pydantic import BaseModel, Field


class Message(BaseModel):
    """A single message in the conversation history."""

    role: str = Field(
        ...,
        description="Role of the message sender: 'user' or 'assistant'",
        pattern="^(user|assistant)$",
    )
    content: str = Field(
        ...,
        description="The text content of the message",
        min_length=1,
    )


class ChatRequest(BaseModel):

    messages: list[Message] = Field(
        ...,
        description="Full conversation history, alternating user/assistant messages",
        min_length=1,
    )


class Recommendation(BaseModel):

    name: str = Field(..., description="Exact assessment name from the SHL catalog")
    url: str = Field(..., description="Exact catalog URL from the SHL catalog")
    test_type: str = Field(
        ...,
        description=(
            "Assessment type code: "
            "K=Knowledge & Skills, P=Personality & Behavior, "
            "A=Ability & Aptitude, B=Biodata & Situational Judgment, "
            "C=Competencies, S=Simulations, D=Development & 360, "
            "E=Assessment Exercises"
        ),
    )


class ChatResponse(BaseModel):

    reply: str = Field(
        ...,
        description="The agent's natural language response to the user",
    )
    recommendations: list[Recommendation] = Field(
        default_factory=list,
        description="1–10 assessment recommendations, empty if still gathering info",
    )
    end_of_conversation: bool = Field(
        default=False,
        description="True only when the agent considers the task complete",
    )
