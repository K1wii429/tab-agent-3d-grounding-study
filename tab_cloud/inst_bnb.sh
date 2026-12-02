/root/miniconda3/bin/pip install bitsandbytes -q 2>&1 | tail -1
/root/miniconda3/bin/python -c 'import bitsandbytes; print("bnb", bitsandbytes.__version__)' 2>&1 | tail -1
