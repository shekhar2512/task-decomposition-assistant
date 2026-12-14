from typing import Literal, Optional
from pydantic import BaseModel, Field, model_validator


class TaskItem(BaseModel):
    """Single decomposed task with explicit dependency IDs."""
    id: str = Field(..., pattern=r"^T\d+$", description="Task ID like T1, T2")
    title: str = Field(..., min_length=3, max_length=120)
    description: str = Field(..., min_length=5)
    depends_on: list[str] = Field(default_factory=list)
    source_evidence: str = Field(
        ...,
        min_length=3,
        description="Exact phrase or requirement from input supporting this task",
    )


class ErrorDetail(BaseModel):
    """Explicit failure information when input is malformed, rejected, or invalid."""
    code: str = Field(..., min_length=2)
    message: str = Field(..., min_length=5)


class DecompositionResponse(BaseModel):
    """Strict output contract for the Task Decomposition Assistant."""
    status: Literal["ok", "incomplete", "rejected", "error"]
    prompt_version: str = Field(..., min_length=2)
    feature_summary: str = Field(default="")
    tasks: list[TaskItem] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    error: Optional[ErrorDetail] = None

    @model_validator(mode="after")
    def validate_contract_rules(self) -> "DecompositionResponse":
        # 1. Valid response must have at least one task and valid dependency IDs
        if self.status == "ok":
            if not self.tasks:
                raise ValueError("status='ok' requires at least one task.")
            valid_ids = {t.id for t in self.tasks}
            if len(valid_ids) != len(self.tasks):
                raise ValueError("Duplicate task IDs are not allowed.")
            for task in self.tasks:
                if task.id in task.depends_on:
                    raise ValueError(f"Task {task.id} cannot depend on itself.")
                unknown = [d for d in task.depends_on if d not in valid_ids]
                if unknown:
                    raise ValueError(f"Task {task.id} has unknown dependencies: {unknown}")

        # 2. Incomplete input must expose what information is missing
        if self.status == "incomplete" and not self.uncertainties:
            raise ValueError("status='incomplete' must list missing details in uncertainties.")

        # 3. Rejected or error responses must include an explicit error object
        if self.status in ("rejected", "error") and self.error is None:
            raise ValueError(f"status='{self.status}' requires an explicit error object.")

        return self