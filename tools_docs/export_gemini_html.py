"""Build the standalone Feishu copy page with Python 3 and markdown-it-py."""
import argparse
import base64
from html import escape
from pathlib import Path
import re

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "reproduction_guide_zh.md"
PAGE = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>用 Gemini 336L 复现机械臂颠球 · 飞书复制版</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#142942;background:#f3f6f9;font:16px/1.82 "Microsoft YaHei","PingFang SC",sans-serif}
header{background:#10243b;color:white;position:sticky;top:0;z-index:1;display:flex;align-items:center;gap:12px;padding:12px 3%;flex-wrap:wrap}
button,select{font:inherit;font-size:14px;cursor:pointer;border:none;border-radius:6px;padding:6px 12px;color:#0b4a75;background:#e6f4fb}
button:hover{background:#bfe7ff}header strong{margin-right:12px}#msg{font-size:13px;color:#d4eef9}
main{width:min(1280px,96%);margin:24px auto;display:grid;grid-template-columns:260px minmax(0,1fr);gap:22px}
aside{position:sticky;top:88px;align-self:start;max-height:calc(100vh - 106px);overflow-y:auto;font-size:14px}
aside a{display:block;color:#26476a;text-decoration:none;padding:6px 8px;line-height:1.55;border-radius:4px}
aside a:hover{background:#dcebf1}aside a.major{font-weight:bold;color:#095781}
article{min-width:0;background:white;padding:2.5% 5%;border:1px solid #dde5ee;border-radius:8px}
section{scroll-margin-top:106px;display:flow-root}a{color:#075b91}h1,h2,h3{line-height:1.42;color:#0e2e4a}
h1{font-size:30px;margin:12px 0}h2{font-size:26px;margin:36px 0 8px;padding:15px 0;border-top:2px solid #bacbd8}
h3{font-size:21px;margin:25px 0 14px}p,li,td,th{overflow-wrap:anywhere}p{margin:.85em 0}li{margin:5px 0}
p:has(img){margin-bottom:0}img{display:block;max-width:100%;height:auto;margin:16px auto 0}
p:has(>em:only-child){color:#4b6178;font-size:14px;margin:7px 0 24px}em{font-style:normal}
table{width:100%;font-size:15px;line-height:1.65;border-collapse:collapse;table-layout:fixed;margin:14px 0 22px}
td,th{padding:9px 12px;text-align:left;border:1px solid #c7d6e0;vertical-align:top}th{background:#e8f1f8}
tr:nth-child(even){background:#f8fafc}table:has(th:nth-child(3)) th:first-child{width:25%}
table:not(:has(th:nth-child(3))) th:first-child{width:38%}
code{font: .92em/1.6 Consolas,monospace;background:#eff4f8;color:#184978}
pre{margin:10px 0 20px;white-space:pre-wrap;overflow-wrap:anywhere;padding:16px;background:#102840;color:#edfbff;border-radius:6px}
pre code{font:14px/1.7 Consolas,monospace;color:inherit;background:transparent}
.actions{float:right;margin:14px 0 4px 12px}.cmdcopy{float:right;font-size:12px;padding:3px 8px;margin:0 0 8px 8px}
.no-copy{user-select:none}.help{font-size:14px;color:#445b70;margin:0 0 12px}
@media(max-width:900px){main{display:block}aside{display:none}header strong{display:none}article{padding:4%}header{gap:6px}h1{font-size:24px}section{scroll-margin-top:150px}td,th{font-size:13px;padding:6px}}
@media print{aside,header,.no-copy{display:none}main,article{display:block;margin:0;padding:0;width:auto;border:0}pre{background:none;color:black}}
</style></head>
<body><header><strong>Gemini 336L　飞书复制版</strong>
<select id="format" aria-label="复制时的表格格式"><option value="table">保留表格</option><option value="plain">表格转段落</option></select>
<button id="all">复制全文</button><button id="part1">复制第一部分</button><button id="part2">复制第二部分</button>
<span id="msg" role="status">可单独复制小节或一段命令</span></header>
<main><aside>@@TOC@@</aside><article>
<div class="help no-copy">在飞书空白段落按 Ctrl+V。若表格错位，选择“表格转段落”再复制。若图片丢失，可右键保存图片，或导入配套的 Word 文档。单段命令请用“复制代码”，核对现场条件后再执行。</div>
@@BODY@@
</article></main>
<script>
const $=s=>document.querySelector(s), msg=$('#msg');
function copyText(plain,rich) {
  let ok=false;
  function handler(e){
    if (!e.clipboardData) return;
    e.clipboardData.setData('text/plain',plain);
    if(rich)e.clipboardData.setData('text/html',rich);
    e.preventDefault();ok=true;
  }
  document.addEventListener('copy',handler);
  try{document.execCommand('copy')}catch(e){}finally{document.removeEventListener('copy',handler)}
  msg.textContent=ok?(rich?'正文已复制，请在飞书空白段落粘贴':'已复制原文，未添加末尾回车'):'复制受限，请选中正文后按 Ctrl+C';
}
function flatten(table){
  const block=document.createDocumentFragment(),rows=Array.from(table.rows);
  const fields=Array.from(rows[0].cells,c=>c.textContent);
  for(const row of rows.slice(1)){
    const p=document.createElement('p');
    for(let i=0;i<row.cells.length;i++){
      if(i)p.append(document.createElement('br'));
      const b=document.createElement('strong');b.textContent=fields[i]+'　';p.append(b);
      for(const node of row.cells[i].childNodes)p.append(node.cloneNode(true));
    }
    block.append(p);
  }
  table.replaceWith(block);
}
function copyBlocks(nodes){
  const body=document.createElement('div');
  for(const node of nodes)for(const e of node.children)body.append(e.cloneNode(true));
  body.querySelectorAll('.no-copy').forEach(e=>e.remove());
  if($('#format').value==='plain')body.querySelectorAll('table').forEach(flatten);
  for(const pre of body.querySelectorAll('pre')){
    const code=pre.querySelector('code');
    pre.style.cssText='white-space:pre-wrap;font-family:Consolas,monospace;background-color:#f1f5f8;padding:10px;';
    code.textContent=code.textContent.replace(/\n$/,'');
    code.style.cssText='white-space:pre-wrap;font-family:Consolas,monospace';
  }
  body.querySelectorAll('table').forEach(e=>e.style.cssText='border-collapse:collapse;width:100%');
  body.querySelectorAll('td,th').forEach(e=>e.style.cssText='border:1px solid #bccddd;vertical-align:top;padding:6px;text-align:left;'+(e.tagName==='TH'?'background-color:#e6eff6;':''));
  body.querySelectorAll('img').forEach(e=>e.style.cssText='max-width:100%;height:auto;');
  const raw=Array.from(body.children,e=>{
    if(e.tagName==='TABLE')return Array.from(e.rows,r=>Array.from(r.cells,c=>c.textContent).join('\t')).join('\n');
    if(e.tagName==='UL'||e.tagName==='OL')return Array.from(e.children,(li,i)=>(e.tagName==='OL'?(i+1)+'. ':'- ')+li.textContent).join('\n');
    const clone=e.cloneNode(true);clone.querySelectorAll('br').forEach(b=>b.replaceWith('\n'));
    clone.querySelectorAll('a').forEach(a=>a.append(' ('+a.href+')'));
    return clone.textContent;
  }).filter(Boolean).join('\n\n');
  copyText(raw,body.innerHTML);
}
for (const sec of document.querySelectorAll('section')){
  if(sec.firstElementChild.tagName==='H2')continue;
  const btn=document.createElement('button');btn.className='no-copy actions';btn.textContent='复制本节';
  btn.onclick=()=>copyBlocks([sec]);sec.prepend(btn);
}
for(const pre of document.querySelectorAll('pre')){
  const btn=document.createElement('button');btn.className='no-copy cmdcopy';btn.textContent='复制代码';
  btn.onclick=()=>copyText(pre.querySelector('code').textContent.replace(/\n$/,''));pre.prepend(btn);
}
$('#all').onclick=()=>copyBlocks(document.querySelectorAll('section'));
$('#part1').onclick=()=>copyBlocks(document.querySelectorAll('section[data-part="1"]'));
$('#part2').onclick=()=>copyBlocks(document.querySelectorAll('section[data-part="2"]'));
</script></body></html>"""


def build():
    md = MarkdownIt("commonmark", {"html": False}).enable("table")
    guide = GUIDE.read_text(encoding="utf-8")
    headings = [t.map[0] for t in md.parse(guide) if t.type == "heading_open"]
    lines = guide.splitlines()
    sections, toc = [], []
    part = 1

    def embed(match):
        path = (GUIDE.parent / match[1]).resolve()
        if not path.is_relative_to(ROOT) or path.suffix not in (".png", ".jpg"):
            raise ValueError(f"Unexpected image: {path}")
        kind = "png" if path.suffix == ".png" else "jpeg"
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return f'src="data:image/{kind};base64,{encoded}"'

    for n, (start, end) in enumerate(zip(headings, headings[1:] + [len(lines)])):
        title = lines[start].lstrip("# ")
        if title.startswith("第二部分"):
            part = 2
        cls = "major" if not lines[start].startswith("### ") else "minor"
        label = "封面与阅读顺序" if not n else title
        toc.append(f'<a href="#s{n}" class="{cls}">{escape(label)}</a>')
        body = md.render("\n".join(lines[start:end]))
        body = re.sub(r'src="([^"]+)"', embed, body)
        sections.append(f'<section id="s{n}" data-part="{part}">{body}</section>')
    return PAGE.replace("@@TOC@@", "\n".join(toc)).replace("@@BODY@@", "\n".join(sections))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create an offline copy page for the Gemini guide")
    parser.add_argument("output", type=Path, nargs="?", default=ROOT / "outputs/gemini-feishu.html")
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(build(), encoding="utf-8")
    print(args.output)
