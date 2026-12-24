"""
E-Com RAG Pipeline Package
Provides modules for hybrid retrieval, RAG strategies, prompts, and formatting.
"""
from .pipeline import ECom_RAG_Pipeline
from .hybrid import Hybrid_Retrieval
from .techniques import stuff, map_reduce, refine
from .formatter import format_response
from .prompts import recommendation_prompt