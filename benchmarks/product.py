"""Standalone certification run for the current runtime."""
import sys
from pathlib import Path
from vllm_ascend_hotreload.product import create

if __name__=="__main__":
    from benchmarks import cert
    llm=create(int(sys.argv[2]))
    try:cert.test(llm,Path(sys.argv[1]))
    finally:llm.llm_engine.engine_core.shutdown()
