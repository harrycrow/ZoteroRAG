from pydantic import BaseModel


class AskRequest(BaseModel):
    query: str


class AskResponse(BaseModel):
    answer: str


class LoadRequest(BaseModel):
    document: str


class LoadResponse(BaseModel):
    message: str
