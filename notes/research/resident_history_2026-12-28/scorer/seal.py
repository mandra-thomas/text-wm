from util import ROOT, file_hash
files=sorted(p for p in ROOT.rglob('*') if p.is_file() and p.name!='SHA256SUMS' and '__pycache__' not in str(p))
(ROOT/'SHA256SUMS').write_text(''.join(file_hash(p)+'  '+str(p.relative_to(ROOT))+'\n' for p in files))
print(file_hash(ROOT/'SHA256SUMS'))
