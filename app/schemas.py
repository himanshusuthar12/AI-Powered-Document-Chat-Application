from datetime import datetime

from pydantic import BaseModel, ConfigDict, EmailStr, Field


class UserCreate(BaseModel):
    email: EmailStr
    password: str = Field(min_length=12, max_length=128)
    role: str = Field(default="user", pattern="^(admin|user)$")
    can_use_ai: bool = True


class UserUpdate(BaseModel):
    is_active: bool | None = None
    can_use_ai: bool | None = None
    role: str | None = Field(default=None, pattern="^(admin|user)$")


class PasswordReset(BaseModel):
    password: str = Field(min_length=12, max_length=128)


class UserOut(BaseModel):
    id: int
    email: str
    role: str
    is_active: bool
    can_use_ai: bool
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class DocumentOut(BaseModel):
    id: int
    filename: str
    status: str
    chunk_count: int
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=8000)
    provider: str = Field(pattern="^(openai|anthropic|google)$")
    model_name: str = Field(min_length=1, max_length=128)


class ChatOut(BaseModel):
    response: str
    citations: list[dict[str, str]]
    provider: str
    model_name: str
    input_tokens: int
    output_tokens: int
    response_time: float
    estimated_cost: float
    cost_currency: str
