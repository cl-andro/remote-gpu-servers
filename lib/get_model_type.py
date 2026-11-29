#!/usr/bin/env python3
import sys
sys.path.insert(0, sys.argv[1])
import kernel_config as k
print(k.CFG.get("__MODEL_TYPE__", "llm"))