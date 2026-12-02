/root/miniconda3/bin/python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.is_available())" 2>&1 | tail -1
/root/miniconda3/bin/pip show torchao 2>/dev/null | head -2
/root/miniconda3/bin/pip show transformers | head -2
