"""Run a live DES interpreter chat."""

from interpreter_llm.schema import DEFAULT_MODEL
from interpreter_llm.session import run_interpreter_session

if __name__ == "__main__":
    run_interpreter_session(DEFAULT_MODEL)
