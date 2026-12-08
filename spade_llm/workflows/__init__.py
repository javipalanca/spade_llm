"""
Workflows: fixed steps with a shared state, saved after each step.

The order of the steps does not depend on an LLM: :class:`Sequential`,
:class:`Parallel`, :class:`Loop` and :class:`Route` combine functions
(:class:`FunctionStep`), agents asked by XMPP (:class:`AgentStep`) and questions to
people (:class:`HumanStep`). A :class:`Workflow` runs them and can resume a run
after a question, an error or a restart; a :class:`WorkflowAgent` serves it as an agent.
"""

from .agent import WorkflowAgent
from .steps import (
    AgentStep,
    FunctionStep,
    HumanStep,
    Loop,
    Parallel,
    Route,
    Sequential,
    Step,
    StepFailed,
)
from .workflow import (
    COMPLETED,
    FAILED,
    INTERRUPTED,
    RUNNING,
    StepContext,
    Workflow,
    WorkflowInterrupted,
    WorkflowQuestion,
    WorkflowResult,
    WorkflowRun,
)

__all__ = [
    "Workflow",
    "WorkflowAgent",
    "WorkflowResult",
    "WorkflowQuestion",
    "WorkflowRun",
    "WorkflowInterrupted",
    "StepContext",
    "Step",
    "StepFailed",
    "FunctionStep",
    "AgentStep",
    "HumanStep",
    "Sequential",
    "Parallel",
    "Loop",
    "Route",
    "RUNNING",
    "COMPLETED",
    "INTERRUPTED",
    "FAILED",
]
