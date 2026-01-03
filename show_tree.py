python3 << 'EOF'
from pathlib import Path

def tree(p='.', pre='', d=0, m=5):
    if d > m: return
    try:
        items = sorted(Path(p).iterdir(), key=lambda x: (not x.is_dir(), x.name))
        skip = {'.jpg','.jpeg','.png','.gif','.pyc'}
        items = [i for i in items if not (i.name.startswith('.') or i.suffix in skip or i.name in {'__pycache__','.git','venv'})]
        for i, item in enumerate(items):
            last = i == len(items) - 1
            print(f"{pre}{'└── ' if last else '├── '}{item.name}{'/' if item.is_dir() else ''}")
            if item.is_dir():
                tree(item, pre + ('    ' if last else '│   '), d + 1, m)
    except: pass

print("BioViL_CXR/")
tree('.', '', 0, 5)
EOF
