import traceback
import sys
# Make sure src is importable
import os
sys.path.append(os.getcwd())

try:
    import main
    main.main()
except Exception:
    traceback.print_exc()
