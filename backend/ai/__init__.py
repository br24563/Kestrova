"""
The AI assistant for Kestrova.

The assistant works on the lens in the Lens Data Editor. A language model
(or the rule-based parser) only emits structured commands; the engine
validates and applies them, and every number in a reply comes from it.

Modules:
    lens_commands - the commands (Pydantic models)
    lens_parser   - the rule-based parser, then Ollama if enabled
    lens_engine   - applies a command to a LensData
    design        - first-order layouts of ideal lenses
    explanations  - explanations and diagnosis from the engine's numbers
"""

from .design import design_from_requirements
from .explanations import diagnose_system, explain_system
from .lens_commands import LensCommand
from .lens_engine import execute_lens_command, lens_context
from .lens_parser import LensCommandParser, LensLLMProvider

__all__ = [
    "LensCommand",
    "LensCommandParser",
    "LensLLMProvider",
    "design_from_requirements",
    "diagnose_system",
    "execute_lens_command",
    "explain_system",
    "lens_context",
]
