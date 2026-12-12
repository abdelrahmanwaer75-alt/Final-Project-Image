import fs from 'node:fs/promises';
import path from 'node:path';
import { pathToFileURL, fileURLToPath } from 'node:url';
import { Presentation, PresentationFile } from 'file:///C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1210-742-0_26.1210.742.0_x64__3k8sg7r9htsxt/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const outDir = path.join(root, 'report');
const buildDir = path.join(root, '.presentation-build');
const skillDir = 'C:/Users/original store/.codex/plugins/cache/openai-primary-runtime/presentations/26.1210.11222/skills/presentations';
const finalPath = path.join(outDir, 'CSE281_Final_Project_Presentation.pptx');
await fs.mkdir(buildDir, {recursive:true});
const W=1280,H=720;
const C={ink:'#12343b',teal:'#0f766e',blue:'#2563eb',mist:'#e6f3f2',paper:'#f8fafc',slate:'#475569',pale:'#dbeafe',white:'#ffffff',orange:'#d97706',red:'#c2410c'};
const p=Presentation.create({slideSize:{width:W,height:H}});
function shape(s,name,x,y,w,h,fill,geom='rect',line='none'){
 return s.shapes.add({name,geometry:geom,position:{left:x,top:y,width:w,height:h},fill,line:{style:'solid',fill:line,width:line==='none'?0:1}});
}
function txt(s,name,text,x,y,w,h,size=24,color=C.ink,bold=false){
 const q=shape(s,name,x,y,w,h,'none','textbox'); q.text=text; q.text.style={fontFamily:'Arial',fontSize:`${size}pt`,color,bold,verticalAlignment:'middle',wrap:true}; return q;
}
function base(title, subtitle, num){
 const s=p.slides.add(); s.background.fill=C.paper;
 shape(s,'top-band',0,0,W,14,C.teal);
 txt(s,'slide-title',title,66,40,1140,54,30,C.ink,true);
 txt(s,'slide-subtitle',subtitle.replace(/[.]\s*$/,''),68,100,1120,48,16,C.slate,false);
 shape(s,'footer-line',68,666,1144,1,'#cbd5e1');
 txt(s,'source-footer','CSE281 · Concrete400 · Final results, Dec 2026',68,672,1050,24,9,C.slate,false);
 txt(s,'slide-number',String(num),1160,672,48,24,9,C.slate,false);
 return s;
}
function bullet(s,label,detail,x,y,w,color=C.teal){
 shape(s,'bullet-dot',x,y+8,12,12,color,'ellipse'); txt(s,'bullet-label',label,x+26,y,w-26,28,18,C.ink,true); txt(s,'bullet-detail',detail,x+26,y+30,w-26,52,13,C.slate,false);
}

// Cover uses a real Concrete400 image as supplied dataset evidence.
{
 const s=p.slides.add(); s.background.fill=C.ink;
 const photo=path.join(root,'data','dataset','images','image_001.jpg');
 s.images.add({blob:new Uint8Array(await fs.readFile(photo)),contentType:'image/jpeg',alt:'Concrete400 concrete surface image',fit:'cover',position:{left:640,top:0,width:640,height:720}});
 shape(s,'cover-overlay',0,0,640,720,C.ink);
 shape(s,'cover-accent',68,120,78,7,C.teal);
 txt(s,'course','CSE281 · DIGITAL IMAGE PROCESSING',68,80,520,34,13,'#99f6e4',true);
 txt(s,'cover-title','Concrete Crack\nDetection and\nSegmentation',68,166,530,215,39,C.white,true);
 txt(s,'cover-subtitle','Classical image processing · Evaluation · HTML demo',70,405,520,68,17,'#cbd5e1',false);
 txt(s,'cover-team','Alamein International University\nDecember 2026',70,590,500,58,13,'#cbd5e1',false);
 s.speakerNotes.text='Cover image: Concrete400 dataset, Zenodo record 21193945 (CC BY 4.0).';
}
{
 const s=base('Project question and scope','Can interpretable image-processing stages produce useful crack masks from concrete photos?',2);
 bullet(s,'Input and output','512 × 512 RGB image → binary crack mask, overlay, pixel area and component boxes',80,190,500);
 bullet(s,'Data','Concrete400: 379 paired images and masks; seed 42 split: 265 Development / 114 Test',80,305,500,C.blue);
 bullet(s,'Approach','NumPy and OpenCV classical methods; no learned model or training split',80,420,500,C.orange);
 shape(s,'metric-panel',660,185,520,330,C.mist,'roundRect');
 txt(s,'metric-title','Primary metric: Intersection over Union',700,220,450,56,22,C.teal,true);
 txt(s,'iou-formula','IoU = |P ∩ G| / |P ∪ G|',700,300,430,80,18,C.ink,true);
 txt(s,'metric-note','Precision, recall and F1 explain the false-positive / false-negative balance.',700,405,430,70,15,C.slate,false);
 s.speakerNotes.text='Dataset facts and metric values: README.md and experiments/run_metadata.json. Concrete400 dataset: https://zenodo.org/records/21193945.';
}
{
 const s=base('Compared methods','Five methods share the same measurement and evaluation code.',3);
 const items=[['Baseline 1','Grayscale → fixed inverse threshold 127'],['Baseline 2','Grayscale → Otsu'],['Pipeline A','CLAHE → Gaussian 5×5 → Otsu'],['Pipeline B','Median 5×5 → CLAHE → adaptive Gaussian (31, C=33) → closing'],['Pipeline C','Black-hat → Otsu → closing → fill holes → remove <20 px']];
 items.forEach((it,i)=>{const yy=168+i*91;shape(s,'method-number',78,yy,46,46,i===0?C.teal:C.blue,'ellipse');txt(s,'method-index',String(i+1),78,yy+1,46,44,17,C.white,true);txt(s,'method-name',it[0],145,yy,275,31,19,C.ink,true);txt(s,'method-stages',it[1],435,yy,735,49,14,C.slate,false);if(i<items.length-1)shape(s,'method-separator',145,yy+67,1024,1,'#cbd5e1');});
 s.speakerNotes.text='Method definitions and parameters: configs/baseline_1.json, baseline_2.json, pipeline_a.json, pipeline_b.json, and pipeline_c.json.';
}
{
 const s=base('Selection and test protocol','Choose on Development only, freeze the method, then report held-out Test performance.',4);
 const flow=[['265','Development','selection & sweeps'],['Freeze','Baseline 1','highest dev mean IoU'],['114','Test','held out until selection'],['118','CFD','external generalization']];
 flow.forEach((it,i)=>{const x=72+i*294;shape(s,'split-box',x,214,250,230,i===1?C.mist:C.white,'roundRect','#cbd5e1');txt(s,'split-value',it[0],x+20,245,210,53,26,i===1?C.teal:C.blue,true);txt(s,'split-name',it[1],x+20,310,210,38,18,C.ink,true);txt(s,'split-purpose',it[2],x+20,355,210,55,13,C.slate,false);if(i<3)txt(s,'flow-arrow','→',x+258,298,35,40,24,C.teal,true);});
 txt(s,'selection-note','Primary metric: mean IoU. No CFD tuning. All compared methods use the same held-out images.',90,500,1090,48,16,C.slate,false);
 s.speakerNotes.text='Split and selection record: experiments/run_metadata.json and configs/final.json. CFD external dataset: https://github.com/cuilimeng/CrackForest-dataset.';
}
{
 const s=base('Held-out results','Baseline 1 leads overall; Pipeline B is the strongest proposed pipeline.',5);
 const vals=[['Baseline 1',.1322,C.teal],['Baseline 2',.0812,'#64748b'],['Pipeline A',.0563,'#94a3b8'],['Pipeline B',.1092,C.blue],['Pipeline C',.0467,'#cbd5e1']];
 txt(s,'chart-label','Mean IoU · error bars show standard deviation',82,156,670,28,13,C.slate,false);
 vals.forEach((v,i)=>{const y=210+i*77;txt(s,'bar-name',v[0],82,y,195,30,16,C.ink,i===0);shape(s,'bar-bg',290,y+3,450,26,'#e2e8f0');shape(s,'bar',290,y+3,450*v[1]/.15,26,v[2]);txt(s,'bar-value',`${v[1].toFixed(4)} ± ${[.1176,.0570,.0361,.0892,.0696][i].toFixed(4)}`,760,y-1,250,32,14,C.ink,true);});
 shape(s,'key-box',1010,210,200,260,C.mist,'roundRect');
 txt(s,'key-title','Selected on\nDevelopment',1030,235,160,58,16,C.teal,true);
 txt(s,'key-number','0.1646',1030,310,160,48,28,C.ink,true);
 txt(s,'key-caption','Baseline 1 mean IoU\n(265 images)',1030,368,160,60,13,C.slate,false);
 txt(s,'metric-context','Test (114): Baseline 1 precision 0.1779 · recall 0.7803 · F1 0.2172',82,610,1090,28,14,C.slate,false);
 s.speakerNotes.text='Numerical source: experiments/test_summary.csv and experiments/development_method_summary.csv. Error bars are per-image standard deviations.';
}
{
 const s=base('What the experiments taught us','More processing stages did not automatically improve segmentation.',6);
 bullet(s,'Ablation','Pipeline B: removing median drops Development IoU 0.0948 → 0.0482',80,170,510);
 bullet(s,'Threshold choice','Replacing adaptive threshold with Otsu drops 0.0948 → 0.0582',80,288,510,C.blue);
 bullet(s,'Caution on CLAHE','No-CLAHE result rises to 0.1587 with C fixed at 33; this needs retuning before attributing causality',80,406,510,C.orange);
 bullet(s,'Detectors','Canny/Hough and point/line masks remain below the threshold baseline',80,524,510,C.red);
 shape(s,'takeaway',670,195,500,345,C.ink,'roundRect');
 txt(s,'takeaway-head','Main takeaway',710,235,420,45,20,'#99f6e4',true);
 txt(s,'takeaway-body','The simplest method wins selection. Texture, shadows and local contrast still dominate the remaining errors.',710,300,415,145,23,C.white,true);
 s.speakerNotes.text='Ablations: experiments/ablation_study_results.csv. Edge and point/line comparisons: experiments/edge_detection_comparison.csv and experiments/point_line_edge_comparison.csv.';
}
{
 const s=base('Robustness, bonus work and limits','The prototype is useful for reproducible experiments, not structural certification.',7);
 bullet(s,'External data','CFD mean IoU 0.0533 ± 0.0587 with the frozen Concrete400 method',80,165,510);
 bullet(s,'Noise study','20 Development images × 3 seeds; performance declines as noise increases',80,275,510,C.blue);
 bullet(s,'Bonus: RLE','Lossless binary-mask run-length encoding; exact round-trip on 114 test masks',80,385,510,C.orange);
 bullet(s,'Quality','17/17 unit tests pass; all five methods smoke-checked on a real image',80,495,510,C.teal);
 shape(s,'warning-panel',660,176,520,370,'#fff7ed','roundRect','#fed7aa');
 txt(s,'warning-title','Use responsibly',700,212,430,45,20,C.red,true);
 txt(s,'warning-body','No physical scale calibration, no field validation, and no demonstrated transfer across sites or cameras. Human and engineering review remain necessary.',700,275,420,160,18,C.ink,false);
 txt(s,'deployment-note','HTML UI is local; Render blueprint is ready, but no public deployment is claimed.',700,465,420,56,13,C.slate,false);
 s.speakerNotes.text='External dataset results: experiments/cfd_generalization_summary.json. Noise: experiments/noise_robustness_summary.csv. RLE: experiments/rle_compression.csv. Test evidence: 17 passing tests and real-image smoke run. CFD repository terms apply: https://github.com/cuilimeng/CrackForest-dataset.';
}
{
 const s=base('Failure analysis: opposite errors from one threshold','The two worst Test examples show missed cracks and excess foreground.',8);
 const cases=[
  {id:'image_117',title:'Missed low-contrast crack',detail:'Only 35 predicted pixels · recall ≈0.007'},
  {id:'image_002',title:'Texture and shadow false positives',detail:'About 183k predicted pixels · precision ≈0.025'},
 ];
 const labels=['Original','Ground truth','Prediction'];
 for(let row=0;row<cases.length;row++){
  const item=cases[row];const y=178+row*220;
  txt(s,'failure-name',item.title,78,y,330,32,17,C.ink,true);
  txt(s,'failure-detail',item.detail,78,y+40,330,55,13,row===0?C.orange:C.red,false);
  for(let col=0;col<labels.length;col++){
   const x=435+col*250;
   txt(s,'failure-image-label',labels[col],x,y,226,22,11,C.slate,true);
   const file=path.join(root,'experiments','failures',item.id,
      ['original.png','ground_truth.png','prediction.png'][col]);
   s.images.add({blob:new Uint8Array(await fs.readFile(file)),contentType:'image/png',alt:`${item.id} ${labels[col]}`,fit:'contain',position:{left:x,top:y+26,width:226,height:152}});
  }
 }
 txt(s,'failure-fix','Most common error: dark aggregate and shadows cross threshold 127. Candidate fix: local background correction, tuned on Development.',80,624,1080,28,12,C.slate,false);
 s.speakerNotes.text='Failure values and images: experiments/test_failure_analysis_worst20.csv and experiments/failures/image_117, image_002. Explain that the proposed illumination correction is future work, not a tested fix.';
}
{
 const s=base('Five members, five speaking turns','Suggested 10-minute discussion · two minutes per person',9);
 const people=[
  ['Ahmed Kamal Ali','Tech lead · data and baselines','Problem, data split, metric and selection'],
  ['Abdelrahman Mohamed Ahmed','Image enhancement','Histograms, enhancement choices and evidence'],
  ['Mohamed Hamed Ahmed','Restoration and frequency','Noise, restoration filters and frequency results'],
  ['Mahmoud Abdenasser Morsi','Segmentation and thresholds','Baselines, edge methods and threshold comparison'],
  ['Rawan Hassan Ahmed','Morphology and evaluation','Ablations, test results, failures and demo'],
 ];
 people.forEach((ppl,i)=>{
  const y=162+i*88;
  shape(s,'speaker-number',78,y+4,38,38,i===4?C.orange:C.teal,'ellipse');
  txt(s,'speaker-index',String(i+1),78,y+4,38,38,14,C.white,true);
  txt(s,'speaker-name',ppl[0],138,y,335,27,16,C.ink,true);
  txt(s,'speaker-work',ppl[1],138,y+30,335,24,11,C.teal,true);
  txt(s,'speaker-topic',ppl[2],500,y+8,660,42,14,C.slate,false);
  if(i<people.length-1)shape(s,'speaker-separator',138,y+69,1020,1,'#cbd5e1');
 });
 txt(s,'contribution-note','Work packages follow the proposed Milestone 1 assignments; review commit ownership separately.',138,618,1010,25,10,C.slate,false);
 s.speakerNotes.text='Suggested speaking sequence assigns each of the five members a two-minute segment. Adjust the speaker handoffs to match who is present. The milestone records proposed roles, not verified commits.';
}
{
 const s=p.slides.add();s.background.fill=C.ink;
 shape(s,'close-accent',76,105,74,7,C.teal);
 txt(s,'close-title','A reproducible baseline\nfor the next iteration',76,160,900,132,36,C.white,true);
 txt(s,'close-summary','Selected method: Baseline 1 · Fixed threshold 127\nHeld-out mean IoU: 0.1322 ± 0.1176\nNext technical step: local illumination correction + new untouched evaluation set',80,345,940,170,20,'#cbd5e1',false);
 txt(s,'close-sources','Concrete400: Zenodo 21193945 · CFD: cuilimeng/CrackForest-dataset',80,640,1040,28,11,'#99f6e4',false);
 s.speakerNotes.text='Concrete400 dataset: https://zenodo.org/records/21193945. CrackForest Dataset: https://github.com/cuilimeng/CrackForest-dataset.';
}

const draft=path.join(buildDir,'candidate.pptx');
await (await PresentationFile.exportPptx(p)).save(draft);
for(let i=0;i<p.slides.items.length;i++){
  const b=await p.export({slide:p.slides.getItem(i),format:'png',scale:1});
  await fs.writeFile(path.join(buildDir,`slide-${i+1}.png`),new Uint8Array(await b.arrayBuffer()));
}
const {finalizePresentation}=await import(pathToFileURL(path.join(skillDir,'container_tools/artifact_tool_utils.mjs')).href);
const requirements={requestedContentSlideCount:9,requiredNativeTableOwnerSlides:[],requiredNativeChartOwnerSlides:[],layoutArgs:['--cover-role','cover']};
await fs.mkdir(path.dirname(finalPath),{recursive:true});
const result=await finalizePresentation({
 ...requirements,workspaceDir:root,candidatePath:draft,finalPath,
 pythonExecutable:'C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1210-742-0_26.1210.742.0_x64__3k8sg7r9htsxt/dependencies/python/python.exe',
 integrityValidatorPath:path.join(skillDir,'container_tools/inspect_presentation_package_integrity.py'),
 layoutValidatorPath:path.join(skillDir,'container_tools/inspect_presentation_layout_geometry.py'),
 layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--cover-role','cover'],
 requiredNativeTableOwnerSlides:[],requiredNativeChartOwnerSlides:[],fontPolicy:{basis:'default'},verifyArtifactToolImport:true,
 receiptPath:path.join(buildDir,'validation.json')
});
console.log(JSON.stringify(result));


