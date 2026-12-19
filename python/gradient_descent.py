"""Convenience entry point for the canonical implementation in deliverables/python."""
from pathlib import Path
import runpy

if __name__ == '__main__':
    runpy.run_path(str(Path(__file__).resolve().parents[1] / 'deliverables/python/gradient_descent.py'), run_name='__main__')
