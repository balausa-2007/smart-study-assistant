from pydantic import BaseModel

class Summary(BaseModel):
    summary: str

class Questions(BaseModel):
    questions: str

class FinalOutput(BaseModel):
    keywords: str
    improvement: str