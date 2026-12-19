/** Editable academic deck. Run with NODE_PATH resolving @oai/artifact-tool. */
import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
const {Presentation,PresentationFile}=await import(process.env.ARTIFACT_TOOL_MODULE || '@oai/artifact-tool');
const ROOT=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..');
const OUT=path.resolve(process.env.SUBMISSION_DIR||path.join(ROOT,'submission'));
const BUILD=path.resolve(process.env.SLIDES_BUILD_DIR||path.join(ROOT,'slides','presentation_source','build'));
await fs.mkdir(OUT,{recursive:true}); await fs.mkdir(BUILD,{recursive:true});
const NAVY='#0B1730', BLUE='#167DB0', CYAN='#43C6D8', INK='#17283C', MUTED='#506176', LIGHT='#EBF3F8', WHITE='#FFFFFF';
const FONT='Arial';
const pres=Presentation.create({slideSize:{width:1280,height:720}});
function text(slide,content,x,y,w,h,size=24,color=INK,bold=false){
 const sh=slide.shapes.add({geometry:'textbox',name:content.slice(0,40),position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
 sh.text=content;sh.text.style={fontFamily:FONT,fontSize:size,color,bold}; return sh;
}
function slide(title,notes,dark=false){const s=pres.slides.add();s.background.fill=dark?NAVY:WHITE;
 text(s,title,70,50,1140,100,42,dark?WHITE:NAVY,true);
 text(s,String(pres.slides.items.length).padStart(2,'0'),1170,660,55,30,16,dark?CYAN:MUTED);
 s.speakerNotes.text=notes;return s;}
function body(s,paras,x=74,y=190,w=1100,size=27,gap=115){paras.forEach((p,i)=>text(s,p,x,y+i*gap,w,gap-10,size));}
function table(s,values,x,y,w,h,widths){const t=s.tables.add({rows:values.length,columns:values[0].length,left:x,top:y,width:w,height:h,values,columnTracks:widths?.map(value=>({mode:'fr',value}))});t.borders.assign({style:'solid',fill:'#D6E2EB',width:0.75});
 for(let r=0;r<values.length;r++)for(let c=0;c<values[0].length;c++){const z=t.getCell(r,c);z.fill=r===0?NAVY:(r%2?WHITE:LIGHT);z.text.style={fontFamily:FONT,fontSize:23,color:r===0?WHITE:INK,bold:r===0};}return t;}
const excelNumber=v=>Number(Number(v).toPrecision(12));
function chart(s,categories,series,x=70,y=180,w=1120,h=400,options={}){series=series.map(z=>({...z,values:z.values?.map(excelNumber),...(z.xValues?{xValues:z.xValues.map(excelNumber)}:{})}));return s.charts.add('bar',{position:{left:x,top:y,width:w,height:h},categories,series,hasLegend:series.length>1,legend:{position:'bottom',textStyle:{typeface:FONT,fontSize:19,fill:MUTED}},barOptions:{direction:'column',grouping:'clustered',gapWidth:100},xAxis:{textStyle:{typeface:FONT,fontSize:18,fill:INK},majorGridlines:null},yAxis:{min:0,max:1,numberFormatCode:'0%',textStyle:{typeface:FONT,fontSize:18,fill:MUTED},majorGridlines:{fill:'#DDE5ED',width:0.7}},chartFill:WHITE,plotAreaFill:WHITE,...options});}
function box(s,label,x,y,w,h=70){const z=s.shapes.add({geometry:'rect',position:{left:x,top:y,width:w,height:h},fill:LIGHT,line:{fill:BLUE,width:1}});text(s,label,x+10,y+12,w-20,h-12,22,INK,true);return z;}
function arrow(s,x,y,w,h=28){s.shapes.add({geometry:'downArrow',position:{left:x,top:y,width:w,height:h},fill:BLUE,line:{fill:'none',width:0}});}
const json=async p=>JSON.parse(await fs.readFile(path.join(ROOT,p),'utf8'));
// The remainder reads immutable experiment exports. No demonstration metrics.
const s1=slide('Explainable and Lightweight\nFake News Detection Using NLP', 'Introduce Concept Integration Assessment 2. The study follows the Phase 1 project and evaluates text-label patterns rather than independent factual truth.',true);
text(s1,'A cross-dataset evaluation of machine learning models',74,225,1100,80,29,CYAN);
text(s1,'Tejaswi Raghavendra Banda\n2024A7PS0173U\nBITS Pilani, Dubai Campus',74,380,1050,150,27,WHITE);
text(s1,'Concept Integration Assessment 2     18 November 2026',74,600,1080,45,20,'#B5C7DA');
const s2=slide('The classification problem','Dataset labels depend on construction and annotation. A model can recognize publisher names and writing conventions without checking an article against evidence. Human review and external sources remain necessary.');
text(s2,'Text features can predict dataset labels.',74,195,1110,100,40,NAVY,true);
text(s2,'A high score does not establish the factual truth of an article.',74,330,1100,110,34,BLUE,true);
text(s2,'Evaluation therefore measures label prediction, transfer across corpora, and the patterns behind each decision.',74,500,1070,100,27);
const s3=slide('Research gap and Phase 1 continuity','Phase 1 identifies five gaps. This implementation targets generalization, resource use and explanation. Multilingual coverage and social-context modeling remain future work. The bibliography audit preserves all fifteen original entries and documents corrections rather than silently replacing them.');
body(s3,['Generalization: performance within one dataset can overstate robustness to new sources and text lengths.','Computational cost: lightweight baselines need measured training time, inference latency and model size.','Interpretability: feature associations can expose shortcuts, but they cannot provide causal or factual proof.'],74,180,1110,28,135);
text(s3,'Multilingual modeling and relational evidence remain outside this implementation.',74,610,1110,45,20,MUTED);
const s4=slide('Measurable research objectives','RQ1 compares classical classifiers and representations under one environment. No transformer model is trained here, so the project cannot establish a matched transformer performance or efficiency advantage. RQ2 evaluates frozen source-trained models on target corpora without target-label tuning. RQ3 explains global coefficients and individual decision contributions.');
body(s4,['RQ1  Compare predictive performance against measured computational expense using classical baselines and feature ablations.','RQ2  Quantify changes in accuracy and macro-F1 on overlap-audited target data without retraining.','RQ3  Examine global feature weights and local explanations, including incorrect predictions.'],74,190,1110,28,140);
const data=await json('results/metrics/slides_data.json');
const exps=data.experiments, cross=data.cross;
const selected=Object.fromEntries(['ISOT','WELFake','LIAR'].map(name=>[name,exps.find(r=>r.dataset===name&&r.selected)]));
if(Object.values(selected).some(r=>!r))throw new Error('Missing validation-selected model results');
const pct=v=>(100*Number(v)).toFixed(1)+'%';
const nfmt=v=>Number(v).toLocaleString('en-US');
const best=selected.ISOT;
const s5=slide('Datasets and preprocessing','All numerical counts come from preprocessing logs. Article datasets use a resource-limited balanced sample after cleaning. LIAR retains official split roles after binary filtering. ISOT and WELFake may share content, so transfer evaluation removes known overlaps. The WELFake source prose conflicts with the downloaded CSV. An ISOT-overlap audit resolves the actual encoding, documented in welfake_label_audit.json. LIAR binary labels retain false and pants-fire versus true and mostly-true, excluding barely-true and half-true. These tasks remain semantically different. Sources: https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/ ; https://zenodo.org/records/4561253 ; https://aclanthology.org/P17-2067/');
const counts=['ISOT','WELFake','LIAR'].map(name=>{const r=data.preprocessing[name];return[name,nfmt(r.raw_rows),nfmt(r.selected_rows),nfmt(exps.find(z=>z.dataset===name).n)];});
table(s5,[['Dataset','Raw rows','Used rows','Test rows'],...counts],74,175,1120,240,[1.3,1,1,1]);
text(s5,'Remove missing or short text, conflicting labels and duplicate groups before splitting.',74,440,1100,70,26);
text(s5,'WELFake CSV labels conflict with source prose. The overlap audit determines the encoding.',74,520,1100,60,23,MUTED);
text(s5,'LIAR is a short-statement stress test. Its truthfulness labels and article-level corpus labels are not equivalent.',74,595,1100,60,23,BLUE,true);
const s6=slide('Implemented system architecture','The editable architecture distinguishes training, selection and inference. Cleaning and duplicate handling precede splitting. Every trainable feature extractor fits on source training rows only. Validation selects the candidate. Evaluation uses held-out data and overlap-audited target sets. Explanations read the trained model. Embeddings appear in the pipeline only when a pretrained resource actually downloads.');
const xs=[72,370,668,966];
const row1=['ISOT / WELFake / LIAR','Clean + label audit','Duplicate grouping','Train / validation / test'];
const row2=['Frozen pipeline','Validation selection','NB / LR / SVM / RF','Training-only features'];
row1.forEach((t,i)=>{box(s6,t,xs[i],180,240,75);if(i<3)s6.shapes.add({geometry:'rightArrow',position:{left:xs[i]+250,top:204,width:38,height:25},fill:BLUE,line:{fill:'none',width:0}});});
arrow(s6,1070,267,30,42);
row2.forEach((t,i)=>{box(s6,t,xs[i],330,240,75);if(i<3)s6.shapes.add({geometry:'leftArrow',position:{left:xs[i]+250,top:354,width:38,height:25},fill:BLUE,line:{fill:'none',width:0}});});
// Training data feeds feature fitting; evaluation and prediction consume the frozen pipeline.
arrow(s6,175,417,30,35);
box(s6,'In-domain + audited transfer evaluation',72,470,538,75);
box(s6,'Global weights + local contributions',668,470,538,75);
s6.shapes.add({geometry:'rightArrow',position:{left:620,top:493,width:38,height:25},fill:BLUE,line:{fill:'none',width:0}});
text(s6,'Inference: new text uses saved preprocessing and classifier, followed by an inspectable prediction.',74,590,1110,65,23);
const hasGlove=exps.some(r=>r.representation==='glove');
const s7=slide('Features, classifiers and validation','The original objective includes word embeddings. The slide states whether that resource was actually included. Hyperparameters and feature ablations are frozen in the experiment configuration before test scoring. No test-label feedback selects the winner. Fixed seed and recorded software versions support reproduction.');
body(s7,[`Representations: word TF-IDF, character TF-IDF, word + character, and a style-feature hybrid${hasGlove?', plus mean pretrained GloVe vectors':'. Pretrained embeddings remain deferred'}.`,'Baselines: Multinomial Naive Bayes, Logistic Regression, Linear SVM and Random Forest.','Selection: validation macro-F1 first. Regularization and preprocessing variants test sensitivity before final evaluation.'],74,180,1110,27,135);
text(s7,`Seed ${data.environment.seed}. ${nfmt(exps.length)} completed candidate evaluations. Positive class: fake-label pattern (1).`,74,610,1100,45,21,BLUE,true);
if(hasGlove)s7.speakerNotes.text += ' GloVe uses pretrained Twitter 25-dimensional vectors. Each document averages recognized token vectors. An all-out-of-vocabulary document receives a zero vector. Multinomial Naive Bayes does not receive signed embedding inputs. Vector resource: https://zenodo.org/records/3237458/files/glove.twitter.27B.25d.txt.gz .';
const s8=slide('Classical model comparison','This chart uses final held-out ISOT scores for the fixed word TF-IDF baseline configurations. These figures do not determine the selected model: validation macro-F1 does. Other representations and all dataset results remain in the complete experiment export. This is a resource-limited experiment and should not be presented as a full-corpus benchmark.');
const baselines=['NB','LR','SVM','RF'].map(model=>exps.find(r=>r.dataset==='ISOT'&&r.model===model&&r.representation==='word'));
if(baselines.some(x=>!x))throw new Error('Missing word baseline metrics');
chart(s8,['Naive Bayes','Logistic','Linear SVM','Random Forest'],[{name:'Accuracy',values:baselines.map(r=>r.accuracy),fill:BLUE},{name:'Macro-F1',values:baselines.map(r=>r.macro_f1),fill:CYAN}],65,190,820,385);
text(s8,'ISOT selected model',925,190,280,50,24,MUTED,true);
text(s8,`${best.model}\n${best.representation}`,925,250,280,100,32,NAVY,true);
text(s8,`${pct(best.accuracy)} accuracy\n${pct(best.macro_f1)} macro-F1`,925,390,280,100,27,BLUE,true);
text(s8,'Held-out test data. Word TF-IDF baselines shown. All candidates and validation scores are archived.',74,610,1110,45,20,MUTED);
const s9=slide('Overlap-audited transfer results','Rows identify the source training corpus and columns the target test corpus. Diagonal scores are held-out in-domain tests. Off-diagonal scores use frozen models without retraining or target-label tuning. The audit excludes source-training and source-validation exact and conservative near duplicates from target tests. WELFake and ISOT remain related in construction. LIAR cells are exploratory task-transfer stress tests, not directly equivalent fake-article benchmarks.');
const names=['ISOT','WELFake','LIAR'];
const matrix=names.map(source=>[source,...names.map(target=>{const r=cross.find(z=>z.source===source&&z.target===target);return r?pct(r.accuracy):'Not comparable';})]);
const t9=table(s9,[['Source / target','ISOT','WELFake','LIAR'],...matrix],74,180,1120,280,[1.4,1,1,1]);
for(let i=0;i<3;i++)for(let j=0;j<3;j++){const r=cross.find(z=>z.source===names[i]&&z.target===names[j]);if(r){const c=t9.getCell(i+1,j+1);c.fill=r.accuracy>=.85?'#C5E5F1':r.accuracy>=.65?'#E5F2F7':'#F1E9DC';}}
text(s9,'Accuracy on target data after overlap filtering',74,490,1110,50,23,MUTED);
const transfer=cross.find(r=>r.source==='ISOT'&&r.target==='WELFake');
text(s9,transfer?`ISOT to WELFake: ${pct(transfer.accuracy)} accuracy on ${nfmt(transfer.n)} retained records.`:'Cross-corpus comparisons require semantic and overlap checks.',74,550,1110,55,28,BLUE,true);
text(s9,'LIAR comparisons measure a change in both text domain and label task.',74,620,1110,40,21,MUTED);
const explanation=data.explanations.ISOT;
if(!explanation)throw new Error('Missing recorded ISOT explanations');
const actualExplanation=explanation.selected_pipeline;
if(!actualExplanation)throw new Error('Missing selected-pipeline explanation. Run python -m src.explain first.');
const s10=slide('Selected-model explanations',`The global and local explanations on this slide use the actual validation-selected pipeline ${actualExplanation.run}. Global importance: ${actualExplanation.global_importance_method}. ${actualExplanation.local_method} The displayed local delta equals the original class-1 score minus the score after deleting all occurrences of that word. The selected RF score is uncalibrated and does not measure factual truth. The separate linear comparator archive, ${explanation.explained_run}, includes exact additive feature-space decompositions and observed classification errors. This is a transparent alternative to LIME, not a LIME surrogate. See results/metrics/explanations.json and figures 08b, 09 and 09b.`);
const gf=actualExplanation.global_importance.slice(0,8).map(z=>({...z,label:JSON.stringify(z.feature.replace(/^word__|^char__/, ''))}));
const mx=Math.max(...gf.map(z=>z.importance))*1.25;
text(s10,'RF character n-gram impurity importance',75,170,710,35,21,MUTED);
chart(s10,gf.map(z=>z.label),[{name:'Global feature importance',values:gf.map(z=>z.importance),fill:BLUE}],60,210,720,350,{barOptions:{direction:'bar',grouping:'clustered',gapWidth:45},yAxis:{min:0,max:mx,numberFormatCode:'0.000',textStyle:{typeface:FONT,fontSize:18,fill:MUTED},majorGridlines:{fill:'#DDE5ED',width:.7}},xAxis:{textStyle:{typeface:FONT,fontSize:21,fill:INK},majorGridlines:null},hasLegend:false});
const local=actualExplanation.cases.find(z=>z.kind==='false_positive')||actualExplanation.cases.find(z=>z.kind==='false_negative')||actualExplanation.cases[0];
text(s10,'Reuters sensitivity',830,185,370,50,26,BLUE,true);
text(s10,`Label ${local.true}     Prediction ${local.pred}\nOriginal fake score ${local.original_score.toFixed(3)}`,830,245,370,100,25);
text(s10,'Original minus deletion score',830,350,370,50,21,MUTED);
const cf=local.effects.slice(0,3).map(z=>`${z.token}: ${z.score_delta>=0?'+':''}${z.score_delta.toFixed(4)}`).join('\n');
text(s10,cf,830,410,370,100,24,NAVY,true);
const strongest=local.effects[0];
const afterLabel=strongest.score_after_deletion>(actualExplanation.score_type==='decision margin'?0:.5)?1:0;
text(s10,`After ${strongest.token==='reuters'?'Reuters':strongest.token} removal: ${strongest.score_after_deletion.toFixed(3)}\nPrediction ${local.pred} changes to ${afterLabel}`,830,520,370,60,22,BLUE,true);
s10.speakerNotes.text += ` Original held-out article ${local.id} has label ${local.true} and predicted label ${local.pred}. Deleting all occurrences of ${strongest.token} from title and body changes the class-1 score from ${local.original_score} to ${strongest.score_after_deletion}. This is a perturbed genuine article, not an unmodified test error.`;
text(s10,`Explained pipeline: ${actualExplanation.run} (selected)`,74,585,1110,35,21,BLUE,true);
text(s10,'RF importance is unsigned and biased. Scores are uncalibrated. Word-deletion effects are nonadditive and noncausal.',74,625,1110,35,20,MUTED);
const s11=slide('Predictive quality and computational expense','These timing measurements compare the same first 100 ISOT held-out records on one machine and include preprocessing. Batch latency is measured per record over repeated batch runs. It is not interchangeable with single-request latency. Training duration covers model fitting. Artifact size comes from compressed serialized pipelines. Process RSS is a shared-process snapshot, not isolated peak model memory. Comparisons with transformer hardware in other publications are not matched efficiency experiments.');
const colors=[BLUE,'#219F93','#9B6954','#7068A8','#DC8D33'];
const efficiencyRuns=[...baselines,best];
s11.charts.add('scatter',{position:{left:70,top:190,width:800,height:390},series:efficiencyRuns.map((r,i)=>({name:i<4?`${r.model} word`:`Selected ${r.model} ${r.representation}`,values:[excelNumber(r.accuracy)],xValues:[excelNumber(r.batch_ms_per_record)],marker:{symbol:'circle',size:13,fill:colors[i]},line:{fill:'none',width:0}})),hasLegend:true,legend:{position:'bottom',textStyle:{typeface:FONT,fontSize:20,fill:INK}},scatterOptions:{style:'marker'},xAxis:{title:{text:'Batch inference latency (ms / record)',textStyle:{typeface:FONT,fontSize:20,fill:INK}},min:0,numberFormatCode:'0.00',textStyle:{typeface:FONT,fontSize:18,fill:MUTED}},yAxis:{title:{text:'Test accuracy',textStyle:{typeface:FONT,fontSize:20,fill:INK}},min:0,max:1,numberFormatCode:'0%',textStyle:{typeface:FONT,fontSize:18,fill:MUTED},majorGridlines:{fill:'#DDE5ED',width:.7}},chartFill:WHITE,plotAreaFill:WHITE});
text(s11,'ISOT selected pipeline',920,190,290,55,24,MUTED,true);
text(s11,`${best.train_seconds.toFixed(2)} s fit\n${best.batch_ms_per_record.toFixed(3)} ms / record\n${(best.artifact_bytes/1048576).toFixed(2)} MiB artifact`,920,280,290,190,28,NAVY,true);
text(s11,'The same 100 ISOT records support each batch timing. Preprocessing and feature extraction are included.',74,615,1120,45,20,MUTED);
const s12=slide('Findings and remaining limits','Conclude only from the recorded experiment. Performance varies with task and corpus construction. Single-seed reduced-scope results do not establish deployment reliability or superiority to a matched transformer. A future full-corpus run should repeat seeds, strengthen overlap grouping and add temporal/source-held-out tests. Retain the distinction between label prediction and factual verification.',true);
text(s12,`ISOT: ${pct(best.accuracy)} accuracy and ${pct(best.macro_f1)} macro-F1\nWELFake: ${pct(selected.WELFake.accuracy)} accuracy\nLIAR: ${pct(selected.LIAR.accuracy)} accuracy`,74,190,1110,155,30,WHITE,true);
text(s12,transfer?`Audited ISOT to WELFake accuracy: ${pct(transfer.accuracy)}.\nAccuracy drops by ${(100*transfer.accuracy_drop).toFixed(1)} percentage points.`:'Corpus transfer requires compatible labels and a leakage audit.',74,390,1110,110,28,CYAN);
text(s12,'Removing Reuters flips one prediction. Reduced samples and one seed limit generalization. Independent evidence remains necessary.',74,550,1100,90,27,WHITE);
for(const [s,source] of [[s5,'results/logs/preprocessing.json and welfake_label_audit.json'],[s7,'results/logs/frozen_search.json; results/logs/environment.json'],[s8,'results/metrics/experiments.csv'],[s9,'results/metrics/cross_dataset.csv; results/logs/cross_overlap_audit.json'],[s10,'results/metrics/explanations.json'],[s11,'results/metrics/experiments.csv; results/logs/environment.json'],[s12,'results/metrics/experiments.csv; results/metrics/cross_dataset.csv']])s.speakerNotes.text += '\nData source: '+source+'.';
const RUNTIME=process.env.CODEX_RUNTIME||path.join(process.env.HOME,'.cache/codex-runtimes/codex-primary-runtime/dependencies');
const SKILL=process.env.PRESENTATIONS_SKILL_DIR||path.join(process.env.HOME,'.codex/plugins/cache/openai-primary-runtime/presentations/26.1116.12020/skills/presentations');
const draft=path.join(BUILD,'candidate.pptx');
await (await PresentationFile.exportPptx(pres)).save(draft);
for(let i=0;i<pres.slides.items.length;i++){
 const s=pres.slides.items[i];
 await fs.writeFile(path.join(BUILD,`slide-${String(i+1).padStart(2,'0')}.png`),new Uint8Array(await (await pres.export({slide:s,format:'png',scale:1})).arrayBuffer()));
 await fs.writeFile(path.join(BUILD,`slide-${String(i+1).padStart(2,'0')}.layout.json`),await (await s.export({format:'layout'})).text());
}
await fs.writeFile(path.join(BUILD,'deck-montage.webp'),new Uint8Array(await (await pres.export({format:'webp',montage:true,scale:.45})).arrayBuffer()));
const {finalizePresentation}=await import(pathToFileURL(path.join(SKILL,'container_tools/artifact_tool_utils.mjs')).href);
await fs.mkdir(path.join(BUILD,'finalized'),{recursive:true});
const stamp=Date.now();
const verified=path.join(BUILD,'finalized',`verified-${stamp}.pptx`);
const validationPath=path.join(BUILD,`validation-${stamp}.json`);
await finalizePresentation({workspaceDir:path.resolve(ROOT,'..'),candidatePath:draft,finalPath:verified,
 explicitTotalSlideCount:12,requiredNativeChartOwnerSlides:[8,10,11],requiredNativeTableOwnerSlides:[5,9],materializeLiteralChartWorkbooks:true,
 pythonExecutable:path.join(RUNTIME,'python/bin/python3'), integrityValidatorPath:path.join(SKILL,'container_tools/inspect_presentation_package_integrity.py'),layoutValidatorPath:path.join(SKILL,'container_tools/inspect_presentation_layout_geometry.py'),
 layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--validate-heading-fit','--require-native-table-slide','5','--require-native-table-slide','9'],fontPolicy:{basis:'design',families:[FONT]},verifyArtifactToolImport:true,receiptPath:validationPath});
await fs.copyFile(verified,path.join(OUT,'2024A7PS0173U_Phase2_Slides.pptx'));
await fs.copyFile(validationPath,path.join(BUILD,'validation-latest.json'));
console.log('Created editable 12-slide deck at '+OUT);
