
'use strict';
let loadedDataset = null;
let taskWasManuallySet = false;
let selectionRevision = 0;
let analyzedRevision = null;
let requestPending = false;
const $ = (id) => document.getElementById(id);
const esc = (value) => String(value ?? '—').replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]));
const fmt = (value, digits=3) => value === null || value === undefined || !Number.isFinite(Number(value)) ? '—' : Number(value).toLocaleString(undefined,{maximumFractionDigits:digits});
const pct = (value) => value === null || value === undefined ? '—' : `${fmt(value,1)}%`;
const bytes = (n) => { const v=Number(n||0); if(v<1024)return `${v} B`; if(v<1048576)return `${(v/1024).toFixed(1)} KB`; return `${(v/1048576).toFixed(2)} MB`; };
function setStatus(message, kind='') { const el=$('statusMessage'); el.textContent=message; el.className=`status-message ${kind}`; }
function parseCsvPreview(text, maxRecords=6) {
  const records=[];let row=[],field='',quoted=false,recordCount=0;
  const pushRecord=()=>{
    row.push(field);field='';
    if(row.some(value=>value!=='')){recordCount++;if(records.length<maxRecords)records.push(row);}
    row=[];
  };
  for(let i=0;i<text.length;i++){
    const ch=text[i];
    if(quoted){
      if(ch==='"'&&text[i+1]==='"'){field+='"';i++;}
      else if(ch==='"')quoted=false;
      else field+=ch;
    }else if(ch==='"'&&field===''){quoted=true;}
    else if(ch===','){row.push(field);field='';}
    else if(ch==='\n'){pushRecord();if(text[i+1]==='\r')i++;}
    else if(ch==='\r'){pushRecord();if(text[i+1]==='\n')i++;}
    else field+=ch;
  }
  if(field!==''||row.length)pushRecord();
  if(!records.length)throw new Error('The selected CSV is empty or has no header row.');
  const headers=records[0].map((name,index)=>name.trim()||`Column ${index+1}`);
  if(new Set(headers).size!==headers.length)throw new Error('The CSV contains duplicate column names. Rename duplicate headers before loading it.');
  const sample=records.slice(1).map(values=>Object.fromEntries(headers.map((name,index)=>[name,values[index]??''])));
  return {headers,rowCount:Math.max(0,recordCount-1),sample};
}
function inferTargetTask(text, targetIndex) {
  let field='',quoted=false,columnIndex=0,isHeader=true;
  let validCount=0,numericCount=0;
  const uniqueValues=new Set();
  const observeField=()=>{
    if(!isHeader&&columnIndex===targetIndex){
      const value=field.trim();
      if(value!==''){
        validCount++;
        const numericValue=Number(value);
        const isNumeric=Number.isFinite(numericValue);
        if(isNumeric)numericCount++;
        uniqueValues.add(isNumeric?`number:${Object.is(numericValue,-0)?0:numericValue}`:`text:${value}`);
      }
    }
  };
  const endField=()=>{observeField();field='';columnIndex++;};
  const endRecord=()=>{endField();if(isHeader)isHeader=false;columnIndex=0;};
  for(let i=0;i<text.length;i++){
    const ch=text[i];
    if(quoted){
      if(ch==='"'&&text[i+1]==='"'){field+='"';i++;}
      else if(ch==='"')quoted=false;
      else field+=ch;
    }else if(ch==='"'&&field==='')quoted=true;
    else if(ch===',')endField();
    else if(ch==='\n'||ch==='\r'){endRecord();if(ch==='\r'&&text[i+1]==='\n')i++;}
    else field+=ch;
  }
  if(field!==''||columnIndex>0)endRecord();
  const uniqueCount=uniqueValues.size;
  const numericShare=validCount?numericCount/validCount:0;
  const uniqueShare=validCount?uniqueCount/validCount:0;
  const suggestedTask=numericShare>=0.98&&uniqueShare>0.5?'regression':'classification';
  return {validCount,numericCount,uniqueCount,numericShare,uniqueShare,suggestedTask};
}
function populateTargetOptions(columns, selected='') {
  const select=$('targetInput');
  select.innerHTML='<option value="">Select the prediction target…</option>'+columns.map(name=>`<option value="${esc(name)}">${esc(name)}</option>`).join('');
  select.value=columns.includes(selected)?selected:'';
  select.disabled=!columns.length;
  updateRunButtons();
}
/** Enable benchmarking only for the selection that completed diagnostics. */
function updateRunButtons() {
  const ready=Boolean(loadedDataset&&$('targetInput').value);
  $('analyzeBtn').disabled=requestPending||!ready;
  $('benchmarkBtn').disabled=requestPending||!ready||analyzedRevision!==selectionRevision;
}
/** Invalidate displayed evidence and any outstanding response for an earlier selection. */
function invalidateSelection() {
  selectionRevision++;
  analyzedRevision=null;
  clearDiagnosticPanels();
  updateRunButtons();
  setStatus('Run Python diagnostics for the current selection.');
}
function clearDiagnosticPanels() {
  $('describeTable').innerHTML='<div class="empty">Run Python diagnostics to calculate descriptive statistics.</div>';
  $('qualityGrid').innerHTML='<div class="empty">Data-quality checks will appear after diagnostics.</div>';
  $('targetProfile').innerHTML='<div class="empty">Target distribution will appear after diagnostics.</div>';
  $('distributionGrid').innerHTML='<div class="empty">Feature distributions will appear after diagnostics.</div>';
  $('targetAssociationChart').innerHTML='<div class="empty">Feature–target metrics will appear after diagnostics.</div>';
  $('targetAssociationTable').innerHTML='';$('pairHeatmap').innerHTML='';$('pairTable').innerHTML='';
  $('recommendationStatus').innerHTML='<div class="empty">Run diagnostics before reviewing model recommendations.</div>';
  $('primaryRecommendation').innerHTML='';$('candidateList').innerHTML='';$('rationaleList').innerHTML='';$('encodingList').innerHTML='';
  $('benchmarkResults').innerHTML='<div class="empty">Run diagnostics first. Then use Benchmark to execute baseline cross-validation.</div>';
  $('topSignalsTable').innerHTML='';$('redundantPairsTable').innerHTML='';$('nextSteps').innerHTML='';$('caveatList').innerHTML='';
}
function cellValue(value) { if(value===null||value===undefined)return '<span class="muted">NULL</span>'; if(typeof value==='number')return esc(fmt(value,5)); if(typeof value==='object')return esc(JSON.stringify(value)); return esc(value); }
function makeTable(rows, columns, empty='No rows to display.') {
  if(!rows || !rows.length)return `<div class="empty">${esc(empty)}</div>`;
  const headers=columns.map(c=>`<th>${esc(c.label)}</th>`).join('');
  const body=rows.map(row=>`<tr>${columns.map(c=>`<td class="${c.numeric?'num-cell':''}">${c.render?c.render(row[c.key],row):cellValue(row[c.key])}</td>`).join('')}</tr>`).join('');
  return `<table><thead><tr>${headers}</tr></thead><tbody>${body}</tbody></table>`;
}
function metric(label,value,detail=''){return `<div class="metric"><div class="label">${esc(label)}</div><div class="value">${esc(value)}</div><div class="detail">${esc(detail)}</div></div>`;}
function qualityItem(title,detail,status=''){return `<div class="quality-item"><strong>${esc(title)} ${status?`<span class="pill ${status}">${esc(status)}</span>`:''}</strong><span>${esc(detail)}</span></div>`;}
function svgWrap(viewBox, content, aria){return `<svg class="chart" viewBox="0 0 ${viewBox[0]} ${viewBox[1]}" role="img" aria-label="${esc(aria)}">${content}</svg>`;}
function renderHistogram(distribution, feature) {
  const bins=distribution.bins||[]; if(!bins.length)return '<div class="empty">No valid numeric values to plot.</div>';
  const W=520,H=230,L=54,R=14,T=10,B=42,plotW=W-L-R,plotH=H-T-B,max=Math.max(1,...bins.map(b=>b.count));
  let s=''; for(let i=0;i<=4;i++){const y=T+plotH*i/4,v=max*(1-i/4);s+=`<line class="gridline" x1="${L}" y1="${y}" x2="${W-R}" y2="${y}"/><text x="${L-8}" y="${y+3}" text-anchor="end">${Math.round(v)}</text>`;}
  const step=plotW/bins.length,barW=Math.max(2,step-3);
  bins.forEach((b,i)=>{const h=(b.count/max)*plotH,x=L+i*step,y=T+plotH-h;s+=`<rect class="bar" x="${x+1}" y="${y}" width="${barW}" height="${h}" rx="2"><title>${esc(b.label)}: ${b.count}</title></rect>`;});
  s+=`<line class="axis" x1="${L}" y1="${T+plotH}" x2="${W-R}" y2="${T+plotH}"/><text x="${L+plotW/2}" y="${H-8}" text-anchor="middle">${esc(feature)}</text><text transform="translate(13 ${T+plotH/2}) rotate(-90)" text-anchor="middle">Frequency / count</text>`;
  s+=`<text x="${L}" y="${H-25}">${esc(fmt(bins[0].left,3))}</text><text x="${W-R}" y="${H-25}" text-anchor="end">${esc(fmt(bins[bins.length-1].right,3))}</text>`;
  return svgWrap([W,H],s,`Histogram of ${feature}; horizontal axis ${feature}, vertical axis frequency`);
}
function renderCategorical(distribution, feature) {
  const rows=distribution.plot_categories||[]; if(!rows.length)return '<div class="empty">No category values to plot.</div>';
  const W=520,H=250,L=48,R=14,T=10,B=68,plotW=W-L-R,plotH=H-T-B,max=Math.max(1,...rows.map(r=>r.count));
  let s='';for(let i=0;i<=4;i++){const y=T+plotH*i/4,v=max*(1-i/4);s+=`<line class="gridline" x1="${L}" y1="${y}" x2="${W-R}" y2="${y}"/><text x="${L-7}" y="${y+3}" text-anchor="end">${Math.round(v)}</text>`;}
  const step=plotW/rows.length,bw=Math.max(7,step-5);rows.forEach((r,i)=>{const h=r.count/max*plotH,x=L+i*step,y=T+plotH-h,label=String(r.category);s+=`<rect class="bar alt" x="${x+2}" y="${y}" width="${bw}" height="${h}" rx="2"><title>${esc(label)}: ${r.count}</title></rect><text transform="translate(${x+step/2} ${T+plotH+10}) rotate(38)" text-anchor="start">${esc(label.length>18?label.slice(0,17)+'…':label)}</text>`;});
  s+=`<line class="axis" x1="${L}" y1="${T+plotH}" x2="${W-R}" y2="${T+plotH}"/><text x="${L+plotW/2}" y="${H-5}" text-anchor="middle">${esc(feature)} · categories</text><text transform="translate(12 ${T+plotH/2}) rotate(-90)" text-anchor="middle">Count</text>`;
  return svgWrap([W,H],s,`Category count chart for ${feature}; horizontal axis ${feature} categories, vertical axis count`);
}
function renderHorizontalBars(rows, labelKey, valueKey, titleLabel, metricLabel) {
  const filtered=rows.filter(r=>Number.isFinite(Number(r[valueKey]))).slice(0,16);if(!filtered.length)return '<div class="empty">No numeric scores available.</div>';
  const W=650,rowH=27,H=60+filtered.length*rowH,L=190,R=48,T=12,plotW=W-L-R,max=Math.max(0.00001,...filtered.map(r=>Number(r[valueKey])));let s='';
  for(let i=0;i<=4;i++){const x=L+plotW*i/4;s+=`<line class="gridline" x1="${x}" y1="${T}" x2="${x}" y2="${H-35}"/><text x="${x}" y="${H-18}" text-anchor="middle">${fmt(max*i/4,3)}</text>`;}
  filtered.forEach((r,i)=>{const y=T+i*rowH+4,w=Number(r[valueKey])/max*plotW;s+=`<text x="${L-9}" y="${y+12}" text-anchor="end">${esc(String(r[labelKey]).slice(0,26))}</text><rect class="bar" x="${L}" y="${y}" width="${Math.max(1,w)}" height="16" rx="3"><title>${esc(r[labelKey])}: ${fmt(r[valueKey],5)}</title></rect><text x="${L+w+6}" y="${y+12}">${fmt(r[valueKey],3)}</text>`;});
  s+=`<text x="${L+plotW/2}" y="${H-2}" text-anchor="middle">${esc(metricLabel)}</text>`;
  return svgWrap([W,H],s,`${titleLabel}; bar length represents ${metricLabel}`);
}
function renderTrainCvChart(scores, primaryMetric) {
  if(!scores||!scores.length||!primaryMetric)return '<div class="empty">No benchmark scores available.</div>';
  const metricName=primaryMetric.replace(/^Mean /,'');
  const trainKey=`Mean Train ${metricName}`;
  const cvKey=`Mean ${metricName}`;
  const rows=scores.filter(row=>Number.isFinite(Number(row[trainKey]))&&Number.isFinite(Number(row[cvKey])));
  if(!rows.length)return '<div class="empty">This benchmark does not contain matching fold-training and CV metrics.</div>';
  const W=650,H=280,L=55,R=14,T=28,B=72,plotW=W-L-R,plotH=H-T-B;
  const max=Math.max(0.00001,...rows.flatMap(row=>[Number(row[trainKey]),Number(row[cvKey])]))*1.12;
  let svg='';
  for(let i=0;i<=4;i++){const y=T+plotH*i/4,v=max*(1-i/4);svg+=`<line class="gridline" x1="${L}" y1="${y}" x2="${W-R}" y2="${y}"/><text x="${L-8}" y="${y+3}" text-anchor="end">${fmt(v,2)}</text>`;}
  const groupW=plotW/rows.length,bw=Math.min(23,groupW*.27);
  rows.forEach((row,i)=>{const cx=L+groupW*(i+.5);[[trainKey,'bar'],[cvKey,'bar alt']].forEach(([key,cls],j)=>{const value=Number(row[key]),h=value/max*plotH,x=cx+(j===0?-bw-2:2),y=T+plotH-h;svg+=`<rect class="${cls}" x="${x}" y="${y}" width="${bw}" height="${h}" rx="3"><title>${esc(row.Model)} · ${key}: ${fmt(value,4)}</title></rect><text x="${x+bw/2}" y="${Math.max(T+9,y-4)}" text-anchor="middle">${fmt(value,2)}</text>`;});svg+=`<text transform="translate(${cx} ${T+plotH+13}) rotate(35)" text-anchor="start">${esc(String(row.Model).slice(0,25))}</text>`;});
  svg+=`<line class="axis" x1="${L}" y1="${T+plotH}" x2="${W-R}" y2="${T+plotH}"/><text x="${L+plotW/2}" y="${H-5}" text-anchor="middle">Model</text><text transform="translate(12 ${T+plotH/2}) rotate(-90)" text-anchor="middle">${esc(metricName)}</text>`;
  svg+=`<rect x="${W-190}" y="5" width="9" height="9" class="bar"/><text x="${W-176}" y="14">Fold train</text><rect x="${W-105}" y="5" width="9" height="9" class="bar alt"/><text x="${W-91}" y="14">CV</text>`;
  return svgWrap([W,H],svg,`Fold training versus cross-validation ${metricName} by model`);
}

function renderHeatmap(pairRows, featureNames) {
  const names=featureNames.slice(0,18);if(!names.length)return '<div class="empty">No features available.</div>';
  const matrix={};pairRows.forEach(p=>{matrix[`${p['Feature 1']}\u0000${p['Feature 2']}`]=p;matrix[`${p['Feature 2']}\u0000${p['Feature 1']}`]=p;});
  const headers=names.map(n=>`<th title="${esc(n)}">${esc(n.length>13?n.slice(0,12)+'…':n)}</th>`).join('');
  const rows=names.map((a,i)=>`<tr><th title="${esc(a)}">${esc(a.length>13?a.slice(0,12)+'…':a)}</th>${names.map((b,j)=>{
    if(i===j)return '<td class="heatmap-diagonal">1.00</td>';
    const p=matrix[`${a}\u0000${b}`];
    const val=p?Number(p.Association):0;
    const alpha=Number.isFinite(val)?Math.max(.12,Math.min(.85,val)):.12;
    return `<td data-heatmap-alpha="${alpha}" title="${esc(a)} ↔ ${esc(b)} · ${esc(p?.Metric||'n/a')}: ${fmt(val,3)}">${p?fmt(val,2):'—'}</td>`;
  }).join('')}</tr>`).join('');
  return `<table class="heatmap"><thead><tr><th>Feature</th>${headers}</tr></thead><tbody>${rows}</tbody></table>`;
}
function renderDistributionCards(items) {
  $('distributionGrid').innerHTML=items.map(item=>{
    const title=`Distribution — ${item.feature}`;
    const chart=item.kind==='numeric'?renderHistogram(item,item.feature):renderCategorical(item,item.feature);
    const details=item.kind==='numeric'&&!item.box?'No finite observations':item.kind==='numeric'?`n=${fmt(item.count,0)} · mean=${fmt(item.box.mean)} · median=${fmt(item.box.median)} · SD=${fmt(item.box.std)} · skew=${fmt(item.box.skewness)} · IQR outliers=${fmt(item.box.iqr_outlier_count,0)}`:`${fmt(item.unique,0)} unique levels · n=${fmt(item.count,0)}`;
    const fullTable=item.kind==='numeric'
      ? makeTable((item.bins||[]).map((b,i)=>({bin:i+1,range:b.label,count:b.count})),[{key:'bin',label:'Bin',numeric:true},{key:'range',label:'Value range'},{key:'count',label:'Frequency',numeric:true}])
      : makeTable(item.categories||[],[{key:'category',label:'Category'},{key:'count',label:'Count',numeric:true}]);
    const infinity=item.positive_infinity||item.negative_infinity
      ? ` · +∞ ${fmt(item.positive_infinity,0)} · −∞ ${fmt(item.negative_infinity,0)}` : '';
    const tableLabel=item.kind==='numeric'?'View all histogram bins':'View all category frequencies';
    return `<article class="chart-card"><h4 class="chart-title">${esc(title)}</h4><p class="chart-subtitle">${esc(item.dtype)} · ${esc(item.kind)} · missing ${fmt(item.missing,0)}${esc(infinity)}</p>${chart}<div class="chart-caption"><span>${esc(details)}</span><span>${item.missing?`Missing ${item.missing}`:'No missing'}</span></div><details class="distribution-details"><summary>${tableLabel}</summary><div class="table-wrap">${fullTable}</div></details></article>`;
  }).join('');
}
function renderOverview(report) {
  const m=report.meta,o=report.overview,q=o.quality;
  $('overviewMeta').textContent=`${m.source_name} · ${new Date(m.generated_at).toLocaleString()}`;
  $('overviewMetrics').innerHTML=[metric('Rows',fmt(m.rows,0),'Original observations'),metric('Columns',fmt(m.columns,0),`${m.features.length} predictors + target`),metric('Memory footprint',bytes(m.memory_bytes),'Deep pandas memory usage'),metric('Missing cells',fmt(q.missing_cells,0),pct(q.missing_pct)+' of all cells')].join('');
  $('schemaTable').innerHTML=makeTable(o.schema,[{key:'feature',label:'Column',render:v=>`<span class="feature-name">${esc(v)}</span>`},{key:'dtype',label:'Pandas dtype'},{key:'role',label:'Role'},{key:'non_null',label:'Non-null',numeric:true},{key:'missing',label:'Missing',numeric:true},{key:'missing_pct',label:'Missing %',numeric:true,render:v=>pct(v)},{key:'unique',label:'Unique',numeric:true},{key:'unique_pct',label:'Unique %',numeric:true,render:v=>pct(v)},{key:'memory_bytes',label:'Memory',numeric:true,render:v=>bytes(v)}]);
  const headRows=o.head||[];const headCols=Object.keys(headRows[0]||{}).map(key=>({key,label:key}));$('headTable').innerHTML=makeTable(headRows,headCols,'The dataset preview is empty.');
  const describeCols=Object.keys(o.describe?.[0]||{}).map(key=>({key,label:key,numeric:!['Feature','top'].includes(key)}));$('describeTable').innerHTML=makeTable(o.describe,describeCols);
  const qualities=[
    qualityItem('Duplicate rows',fmt(q.duplicate_rows,0),'Exact duplicates across all source columns',q.duplicate_rows?'warn':'good'),
    qualityItem('Constant columns',q.constant_columns.length?q.constant_columns.join(', '):'None detected','One observed non-missing value',q.constant_columns.length?'warn':'good'),
    qualityItem('All-missing columns',q.all_missing_columns.length?q.all_missing_columns.join(', '):'None detected','No observed values in these fields',q.all_missing_columns.length?'bad':'good'),
    qualityItem('Identifier-like candidates',q.identifier_candidates.length?q.identifier_candidates.join(', '):'None flagged','Categorical fields with very high unique ratios; validate semantics',q.identifier_candidates.length?'warn':'good'),
    qualityItem('Columns with missing values',q.columns_with_missing.length?q.columns_with_missing.join(', '):'None',`${q.columns_with_missing.length} columns contain at least one missing value`,q.columns_with_missing.length?'warn':'good'),
    qualityItem('Target coverage',`${fmt(report.associations.summary.n_rows_used,0)} valid rows · ${fmt(report.associations.summary.n_rows_dropped_for_target,0)} dropped`,`Rows with missing/invalid target are excluded from association metrics`,report.associations.summary.n_rows_dropped_for_target?'warn':'good')
  ];$('qualityGrid').innerHTML=qualities.join('');
  const targetDist=report.distributions.find(d=>d.feature===m.target);if(targetDist){$('targetProfile').innerHTML=`<article class="chart-card"><h4 class="chart-title">Target distribution — ${esc(m.target)}</h4><p class="chart-subtitle">${esc(m.task_type)} · count by target value</p>${targetDist.kind==='numeric'?renderHistogram(targetDist,m.target):renderCategorical(targetDist,m.target)}</article><article class="card"><h3>Target metadata</h3><p class="sub">Prediction label and rows used by the diagnostics.</p><div class="quality-list">${qualityItem('Target column',m.target)}${qualityItem('Task type',m.task_type)}${qualityItem('Rows used',fmt(report.associations.summary.n_rows_used,0))}${qualityItem('Class count',report.associations.summary.class_count??'Not applicable')}${qualityItem('Class imbalance ratio',report.associations.summary.class_imbalance_ratio?`${fmt(report.associations.summary.class_imbalance_ratio,2)} : 1`:'Not applicable')}</div></article>`;}else{$('targetProfile').innerHTML='<div class="empty">Target distribution unavailable.</div>';}
}
function renderExplore(report) {
  const assoc=report.associations,features=assoc.feature_target,pairs=assoc.feature_feature;
  $('associationMeta').textContent=`${fmt(assoc.summary.n_pairs_evaluated,0)} feature pairs · threshold ${fmt(assoc.summary.redundancy_threshold,2)}`;
  renderDistributionCards(report.distributions);
  $('targetAssociationChart').innerHTML=renderHorizontalBars(features,'Feature','Mutual Information (nats)','Feature target MI ranking','Mutual information (nats)');
  const metricKeys=['Type','Pearson r','Spearman rho','Eta',"Bias-corrected Cramer's V","Theil's U (target | feature)",'Mutual Information (nats)','MI Rank','Missing Rate'];
  $('targetAssociationTable').innerHTML=makeTable(features,metricKeys.map(k=>({key:k,label:k,numeric:!['Type'].includes(k),render:(v)=>k==='Missing Rate'?pct(Number(v)*100):cellValue(v)})));
  const heatmap=$('pairHeatmap');
  heatmap.innerHTML=renderHeatmap(pairs,report.meta.features);
  // Apply the clamped numeric opacity without parsing an inline style string.
  heatmap.querySelectorAll('[data-heatmap-alpha]').forEach(cell=>{
    cell.style.backgroundColor=`rgba(56,189,248,${cell.dataset.heatmapAlpha})`;
  });
  $('pairTable').innerHTML=makeTable(pairs,[{key:'Feature 1',label:'Feature 1'},{key:'Feature 2',label:'Feature 2'},{key:'Relationship',label:'Pair type'},{key:'Metric',label:'Primary metric'},{key:'Association',label:'Association',numeric:true},{key:'Pearson |r|',label:'|Pearson|',numeric:true},{key:'Spearman |rho|',label:'|Spearman|',numeric:true},{key:'Eta',label:'Eta',numeric:true},{key:"Bias-corrected Cramer's V",label:"Cramér's V",numeric:true},{key:'Theil U (Feature 2 | Feature 1)',label:'Theil U 2|1',numeric:true},{key:'Theil U (Feature 1 | Feature 2)',label:'Theil U 1|2',numeric:true},{key:'Flagged at threshold',label:'Flagged',render:v=>v?'<span class="pill warn">Review</span>':'<span class="pill">No</span>'}]);
}
function renderRecommend(report) {
  const r=report.recommendation;
  $('primaryRecommendation').innerHTML=`<div class="eyebrow">Primary strategy</div><h3>${esc(r.primary_strategy)}</h3><p class="sub">${esc(r.confidence)}</p><div class="pill">${esc(r.analysis_mode)}</div>${r.existing_cv_leader?`<div class="callout spaced-section"><strong>Previously observed CV leader</strong><p>${esc(r.existing_cv_leader.model)} · ${esc(r.existing_cv_leader.metric)}: ${fmt(r.existing_cv_leader.value,4)}</p><p>Fold train–CV gaps: ${esc(Object.entries(r.existing_cv_leader.train_cv_gaps||{}).map(([k,v])=>`${k}: ${fmt(v,4)}`).join(' · ')||'Not available')}</p><p>${esc(r.cv_based_guidance||'')}</p></div>`:''}`;
  $('candidateList').innerHTML=(r.candidate_models||[]).map((model,i)=>`<div class="candidate"><span class="candidate-index">${i+1}</span><div><strong>${esc(model)}</strong><p>${i===0?'Reference / regularized baseline':i===1?'Simple model or alternative family':'Nonlinear / higher-capacity candidate; validate carefully'}</p></div></div>`).join('');
  $('rationaleList').innerHTML=(r.rationale||[]).map(x=>`<li>${esc(x)}</li>`).join('');$('encodingList').innerHTML=(r.encoding_guidance||[]).map(x=>`<li>${esc(x)}</li>`).join('');
  $('caveatList').innerHTML=(r.caveats||[]).map(x=>`<li>${esc(x)}</li>`).join('');$('nextSteps').innerHTML=(r.next_steps||[]).map(x=>`<li>${esc(x)}</li>`).join('');
  $('topSignalsTable').innerHTML=makeTable(r.metric_evidence||[],[{key:'feature',label:'Feature'},{key:'type',label:'Type'},{key:'mutual_information_nats',label:'MI (nats)',numeric:true},{key:'type_specific_metrics',label:'Type-specific metrics',render:v=>esc(Object.entries(v||{}).map(([k,x])=>`${k}: ${fmt(x,3)}`).join(' · ')||'—')},{key:'mi_rank',label:'Rank',numeric:true},{key:'missing_rate',label:'Missing rate',numeric:true,render:v=>pct(Number(v)*100)}]);
  $('redundantPairsTable').innerHTML=makeTable(r.redundant_feature_pairs||[],[{key:'feature_1',label:'Feature 1'},{key:'feature_2',label:'Feature 2'},{key:'metric',label:'Metric'},{key:'association',label:'Score',numeric:true}]);
  const benchmarkTitle=report.meta.benchmark_match==='exact_experiment'?'Benchmark results for this experiment':'Compatible benchmark history';
  if(r.benchmark_available&&r.benchmark){$('recommendationStatus').innerHTML=`<div class="callout"><strong>${benchmarkTitle}</strong><p>These explicitly requested cross-validation results match the current dataset signature, target, task, categorical overrides and excluded-feature set. The recommendation tab displays the results; it does not start experiments by itself.</p></div>`;const b=r.benchmark;$('benchmarkResults').innerHTML=`<div class="card"><div class="grid three">${metric('CV strategy',b.summary.cv,`${b.summary.cv_splits} folds`)}${metric('Primary metric',b.summary.primary_metric,'See per-model table')}${metric('Rows evaluated',fmt(b.summary.n_rows,0),'Predictors '+b.summary.n_features)}</div><div class="chart-card benchmark-chart"><h4 class="chart-title">Fold-training vs cross-validation · ${esc(b.summary.primary_metric)}</h4><p class="chart-subtitle">Compare fit-fold scores against held-out fold scores. These are not independent test-set estimates.</p>${renderTrainCvChart(b.scores,b.summary.primary_metric)}</div><div class="table-wrap">${makeTable(b.scores,Object.keys(b.scores[0]||{}).map(k=>({key:k,label:k,numeric:k!=='Model'})))}</div><p class="sub benchmark-interpretation">${esc(r.cv_interpretation)}</p></div>`;}else{$('recommendationStatus').innerHTML='<div class="callout warning"><strong>No matching training / CV metrics are available</strong><p>No model was trained, and no cross-validation results were inferred from feature correlations. The current shortlist is exploratory. Use the <strong>Benchmark</strong> button above to run baseline cross-validation, or invoke <code>eda-studio-benchmark</code> from your terminal.</p></div>';$('benchmarkResults').innerHTML='<div class="empty">No CV benchmark is attached to this report. This is expected for diagnostics-only runs.</div>';}
}
function renderReport(report) {
  const reportColumns=(report.overview?.schema||[]).map(column=>column.feature);
  if(reportColumns.length)populateTargetOptions(reportColumns,report.meta.target);
  $('taskInput').value=report.meta.task_type;
  $('schemaTitle').textContent='Column schema & missingness';
  $('schemaDescription').textContent='Every source column, inferred dtype, role, non-null count, unique values, and memory footprint.';
  $('excludeInput').value=(report.meta.excluded_features||[]).join(', ');
  renderOverview(report);renderExplore(report);renderRecommend(report);
  setStatus(`Loaded ${report.meta.source_name}: ${fmt(report.meta.rows,0)} rows × ${fmt(report.meta.columns,0)} columns. Python diagnostics complete; no experiment was run.`, 'success');
}
function activateTab(name) {
  document.querySelectorAll('.tab').forEach(btn=>{const active=btn.dataset.tab===name;btn.setAttribute('aria-selected',String(active));});
  document.querySelectorAll('.tab-panel').forEach(panel=>{const active=panel.id===({overview:'panelOverview',explore:'panelExplore',recommend:'panelRecommend'}[name]);panel.classList.toggle('active',active);panel.hidden=!active;});
}
document.querySelectorAll('.tab').forEach(btn=>btn.addEventListener('click',()=>activateTab(btn.dataset.tab)));
$('csvFile').addEventListener('change',()=>{
  loadedDataset=null;
  taskWasManuallySet=false;
  $('loadDatasetBtn').disabled=!$('csvFile').files[0];
  $('loadDatasetBtn').textContent='Load dataset';
  $('targetInput').innerHTML='<option value="">Load a dataset first</option>';$('targetInput').disabled=true;
  invalidateSelection();
  if($('csvFile').files[0])setStatus(`${$('csvFile').files[0].name} selected. Click Load dataset to preview its columns and choose the target.`);
});
$('loadDatasetBtn').addEventListener('click',async()=>{
  const file=$('csvFile').files[0];if(!file){setStatus('Choose a CSV file first.','error');return;}
  $('loadDatasetBtn').disabled=true;$('loadDatasetBtn').innerHTML='<span class="loading"></span>Loading…';
  try{
    const csvText=await file.text();
    if(file!==$('csvFile').files[0])return;
    const preview=parseCsvPreview(csvText);
    loadedDataset={file,csvText,headers:preview.headers,rowCount:preview.rowCount,sample:preview.sample,targetProfiles:{}};
    populateTargetOptions(preview.headers);
    $('schemaTitle').textContent='CSV columns (preview)';
    $('schemaDescription').textContent='Detected from the selected file. Full dtypes, missingness, and schema diagnostics appear after running Python diagnostics.';
    $('overviewMeta').textContent=`${file.name} · awaiting diagnostics`;
    $('overviewMetrics').innerHTML=[metric('Rows',fmt(preview.rowCount,0),'CSV data records'),metric('Columns',fmt(preview.headers.length,0),'Detected CSV fields'),metric('File size',bytes(file.size),'Selected local file'),metric('Target','Not selected','Choose a target column below')].join('');
    $('schemaTable').innerHTML=makeTable(preview.headers.map((feature,index)=>({feature,position:index+1})),[{key:'position',label:'#',numeric:true},{key:'feature',label:'CSV column'}]);
    $('headTable').innerHTML=makeTable(preview.sample,preview.headers.map(name=>({key:name,label:name})),'The CSV contains a header but no data rows.');
    invalidateSelection();
    activateTab('overview');
    setStatus(`Loaded ${file.name}: ${fmt(preview.rowCount,0)} rows × ${fmt(preview.headers.length,0)} columns. Select the target column, then run Python diagnostics.`, 'success');
  }catch(error){if(file===$('csvFile').files[0]){loadedDataset=null;$('targetInput').disabled=true;updateRunButtons();setStatus(error.message,'error');}}
  finally{if(file===$('csvFile').files[0]){$('loadDatasetBtn').disabled=false;$('loadDatasetBtn').textContent='Load dataset';}}
});
$('targetInput').addEventListener('change',()=>{
  invalidateSelection();
  const selectedTarget=$('targetInput').value;
  if(loadedDataset&&selectedTarget&&!taskWasManuallySet){
    const targetIndex=loadedDataset.headers.indexOf(selectedTarget);
    const profile=loadedDataset.targetProfiles[targetIndex]||(loadedDataset.targetProfiles[targetIndex]=inferTargetTask(loadedDataset.csvText,targetIndex));
    $('taskInput').value=profile.suggestedTask;
    if(profile.suggestedTask==='regression'){
      setStatus(`Target "${selectedTarget}" looks continuous (${fmt(profile.uniqueCount,0)} unique numeric values across ${fmt(profile.validCount,0)} non-missing rows). Prediction task set to Regression. Change it manually if this is actually a classification target.`, 'success');
    }
  }
  if(loadedDataset)$('overviewMetrics').innerHTML=[metric('Rows',fmt(loadedDataset.rowCount,0),'CSV data records'),metric('Columns',fmt(loadedDataset.headers.length,0),'Detected CSV fields'),metric('File size',bytes(loadedDataset.file.size),'Selected local file'),metric('Target',$('targetInput').value||'Not selected','Selected prediction label')].join('');
});
$('taskInput').addEventListener('change',()=>{taskWasManuallySet=true;invalidateSelection();});
for(const id of ['categoricalInput','excludeInput'])$(id).addEventListener('input',invalidateSelection);
$('analyzeBtn').addEventListener('click',async()=>{
  if(requestPending)return;
  if(!loadedDataset){setStatus('Load a dataset before running diagnostics.','error');return;}
  const target=$('targetInput').value,task_type=$('taskInput').value,categorical_features=$('categoricalInput').value.split(',').map(v=>v.trim()).filter(Boolean);
  if(!target){setStatus('Select the target column before running diagnostics.','error');return;}
  const revision=selectionRevision;
  analyzedRevision=null;
  requestPending=true;updateRunButtons();
  $('analyzeBtn').innerHTML='<span class="loading"></span>Analysing in Python…';
  setStatus(`Uploading ${loadedDataset.file.name} to the local Python process…`);
  try{
    const excluded_features=$('excludeInput').value.split(',').map(v=>v.trim()).filter(Boolean);
    const response=await fetch('/api/analyze',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({csv:loadedDataset.csvText,filename:loadedDataset.file.name,target,task_type,categorical_features,excluded_features})});
    const payload=await response.json();
    if(revision!==selectionRevision)return;
    if(!response.ok)throw new Error(payload.error||'Analysis failed');
    renderReport(payload.report);activateTab('overview');analyzedRevision=revision;
  }catch(error){if(revision===selectionRevision)setStatus(error.message,'error');}
  finally{requestPending=false;updateRunButtons();$('analyzeBtn').textContent='Run Python diagnostics';}
});
$('benchmarkBtn').addEventListener('click',async()=>{
  if(requestPending)return;
  if(!loadedDataset||analyzedRevision!==selectionRevision){setStatus('Load a dataset and run diagnostics before benchmarking.','error');return;}
  const revision=selectionRevision;
  const target=$('targetInput').value,task_type=$('taskInput').value;
  const categorical_features=$('categoricalInput').value.split(',').map(v=>v.trim()).filter(Boolean);
  const excluded_features=$('excludeInput').value.split(',').map(v=>v.trim()).filter(Boolean);
  requestPending=true;updateRunButtons();
  $('benchmarkBtn').innerHTML='<span class="loading"></span>Benchmarking…';
  setStatus('Requesting explicit baseline cross-validation from the local Python server…');
  try{
    const response=await fetch('/api/benchmark',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({csv:loadedDataset.csvText,filename:loadedDataset.file.name,target,task_type,categorical_features,excluded_features})});
    const payload=await response.json().catch(()=>({}));
    if(revision!==selectionRevision)return;
    if(!response.ok)throw new Error(payload.error||`Benchmark request failed (${response.status}).`);
    const report=payload.report;
    if(!report?.recommendation?.benchmark_available||report.meta?.benchmark_match!=='exact_experiment')throw new Error('The server response did not include matching benchmark results.');
    renderReport(report);activateTab('recommend');
    setStatus('Baseline benchmark complete. Results are displayed in Tab 3.','success');
  }catch(error){
    if(revision!==selectionRevision)return;
    $('benchmarkResults').innerHTML=`<div class="callout warning"><strong>Benchmark execution failed</strong><p>${esc(error.message)}</p><p>Check the terminal running EDA Studio for the full Python benchmark log. Correct the reported issue and try again.</p></div>`;
    activateTab('recommend');setStatus(`Benchmark failed: ${error.message}`,'error');
  }finally{requestPending=false;updateRunButtons();$('benchmarkBtn').textContent='Benchmark';}
});
async function loadCurrentReport(){const revision=selectionRevision;try{const response=await fetch('/api/report');const report=await response.json();if(revision!==selectionRevision)return;if(!response.ok)throw new Error(report.error||'Could not load report');renderReport(report);}catch(error){if(revision===selectionRevision)setStatus(`${error.message}. Start the app with: eda-studio --serve`, 'error');}}
loadCurrentReport();
