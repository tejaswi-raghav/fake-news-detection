"""Build editable PPTX using the Codex bundled Artifact Tool JavaScript runtime.

Set SLIDES_NODE and ARTIFACT_TOOL_MODULE to use another available installation.
The scientific Python environment alone does not include this optional document tool.
"""
import os
import csv
import json
import hashlib
from pathlib import Path
import subprocess
import sys

def main():
    root=Path(__file__).resolve().parents[1]
    def records(name):
        target=root/'results/metrics'/name
        if not target.exists():
            sys.exit(f'Missing {target}. Run the experiment pipeline first. Slides require actual results.')
        output=[]
        for row in csv.DictReader(target.open()):
            for key,value in row.items():
                if value in ('True','False'): row[key]=value=='True'
                else:
                    try: row[key]=float(value)
                    except (ValueError,TypeError): pass
            output.append(row)
        return output
    data={'experiments':records('experiments.csv'),'cross':records('cross_dataset.csv')}
    for key,name in [('preprocessing','results/logs/preprocessing.json'),('selection','results/metrics/selection.json'),('explanations','results/metrics/explanations.json'),('environment','results/logs/environment.json')]:
        target=root/name
        if not target.exists(): sys.exit(f'Missing {target}. Run the experiment pipeline first.')
        data[key]=json.loads(target.read_text())
    (root/'results/metrics/slides_data.json').write_text(json.dumps(data,indent=2))
    runtime=Path.home()/'.cache/codex-runtimes/codex-primary-runtime/dependencies'
    node=Path(os.environ.get('SLIDES_NODE',str(runtime/'node/bin/node')))
    module=Path(os.environ.get('ARTIFACT_TOOL_MODULE',str(runtime/'node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs')))
    if not node.is_file() or not module.is_file():
        sys.exit('Slide rebuild needs the Codex bundled Artifact Tool runtime. Set SLIDES_NODE and ARTIFACT_TOOL_MODULE to existing installations. The submitted PPTX can be opened and edited independently in PowerPoint.')
    env=os.environ.copy();env['ARTIFACT_TOOL_MODULE']=str(module);env.setdefault('RUNTIME_NODE_MODULES',str(module.parents[3]))
    subprocess.run([str(node),str(Path(__file__).with_suffix('.mjs'))],env=env,check=True)
    sources=['results/metrics/experiments.csv','results/metrics/cross_dataset.csv','results/metrics/explanations.json','results/logs/preprocessing.json','results/logs/environment.json']
    manifest={'builder':'scripts/build_slides.mjs','slide_count':12,'sources':{name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in sources},'metric_policy':'All displayed figures are derived from these experiment exports. Accuracy and macro-F1 round to one decimal percent. Latencies use ms per record. Editable chart caches round to 12 significant digits for Excel compatibility; raw experiment exports retain full precision.'}
    (root/'results/logs/slides_source_manifest.json').write_text(json.dumps(manifest,indent=2))
if __name__=='__main__':main()
