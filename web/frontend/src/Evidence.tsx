import {useState} from 'react';
import {Info} from 'lucide-react';
import {CartesianGrid,Legend,Line,LineChart,ReferenceArea,ResponsiveContainer,Tooltip,XAxis,YAxis} from 'recharts';

// Trang "Bằng chứng S-NIAH": chỉ đọc số từ /api/reference/sniah (docs/*.json do notebook Kaggle sinh ra).
type Any=any;
const VAR_LABEL:Record<string,string>={titans:'Titans (LMM)',titans_lowbias:'Titans · cổng ghi khởi tạo đóng',titans_surprise:'Titans · cổng ghi theo surprise',titans_mask:'Titans · cổng ghi có giám sát',titans_hc:'Titans · cắt norm cứng',titans_mask_hc:'Titans · cổng ghi có giám sát + cắt norm cứng',linear:'Memory tuyến tính',no_momentum:'Bỏ momentum',no_decay:'Bỏ weight decay',ttt_linear:'TTT-Linear',swa_only:'Chỉ SWA (không memory)'};
const VAR_COLOR:Record<string,string>={titans:'var(--chart-titans)',titans_lowbias:'var(--chart-full)',titans_surprise:'#c9a227',titans_mask:'#3f9b6b',titans_hc:'#d0624a',titans_mask_hc:'#2b7a9e',linear:'var(--chart-a1)',no_momentum:'var(--chart-a2)',no_decay:'var(--chart-a3)',ttt_linear:'var(--chart-ttt)',swa_only:'var(--chart-window)'};
const TASK_LABEL:Record<string,string>={pk:'S-NIAH-PK · passkey trong nhiễu lặp',n:'S-NIAH-N · số trong văn bản',w:'S-NIAH-W · chuỗi kiểu UUID',mk:'MK-NIAH · 4 needle cạnh tranh'};
const MODE_LABEL:Record<string,string>={window:'Qwen thuần (window)',full:'Toàn văn (cận trên)',titans_v3:'Titans v3',ttt_v3:'TTT-Linear v3',titans_v1:'Titans v1 (cũ)'};
const MODE_COLOR:Record<string,string>={window:'var(--chart-window)',full:'var(--chart-full)',titans_v3:'var(--chart-titans)',ttt_v3:'var(--chart-ttt)',titans_v1:'var(--chart-a3)'};
const pct=(x:number|null|undefined)=>x==null||Number.isNaN(x)?'—':(x*100).toLocaleString('vi-VN',{maximumFractionDigits:1})+'%';
const ci=(c?:number[])=>c?`${pct(c[0])} – ${pct(c[1])}`:'—';
const kfmt=(L:number)=>L>=1024?`${L/1024}K`:String(L);

function Chart({data,xKey,lines,dark,yMax=1,xLabel}:{data:Any[];xKey:string;lines:{key:string;label:string;color:string;bold?:boolean}[];dark:boolean;yMax?:number;xLabel:(v:Any)=>string}){
 const grid=dark?'#293538':'#dce5de',axis=dark?'#79898a':'#687a72';
 return <div className="chart-area"><ResponsiveContainer width="100%" height="100%"><LineChart data={data} margin={{top:8,right:12,left:-8,bottom:4}}><CartesianGrid stroke={grid} vertical={false}/><XAxis dataKey={xKey} stroke={axis} tickFormatter={xLabel} fontSize={10}/><YAxis domain={[0,yMax]} stroke={axis} tickFormatter={(v)=>`${Math.round(v*100)}%`} fontSize={10}/><Tooltip formatter={(v:Any)=>pct(Number(v))} labelFormatter={xLabel} contentStyle={{background:dark?'#172123':'#fff',border:`1px solid ${dark?'#344447':'#d6e0d8'}`,fontSize:11}}/><Legend wrapperStyle={{fontSize:10}}/>{lines.map(l=><Line key={l.key} dataKey={l.key} name={l.label} stroke={l.color} strokeWidth={l.bold?3:1.6} dot={{r:l.bold?3:2}} isAnimationActive={false}/>)}</LineChart></ResponsiveContainer></div>;
}

function Mechanism({m,trace,dark}:{m:Any;trace:Any;dark:boolean}){
 const tasks:string[]=m.config.tasks,lens:number[]=m.config.eval_lens,variants:string[]=m.config.variants;
 const [task,setTask]=useState(tasks[0]);
 const acc=(v:string,t:string,L:number)=>m.results.find((r:Any)=>r.variant===v&&r.task===t&&r.length===L);
 const data=lens.map(L=>Object.fromEntries([['L',L],...variants.map(v=>[v,acc(v,task,L)?.acc])]));
 const maxL=lens[lens.length-1];
 const tr=trace?.traces?.titans_n;
 const traceData=tr?tr.lr.map((x:number,i:number)=>({i,lr:x,surprise:tr.surprise[i],decay:tr.decay?.[i]})):[];
 const spans:number[][]=[];if(tr){let s=-1;tr.kind.forEach((k:number,i:number)=>{if(k===1&&s<0)s=i;if(k!==1&&s>=0){spans.push([s,i-1]);s=-1}})}
 return <>
  <div className="truth"><Info size={18}/><div><b>{m.source}</b><p>Mô hình nhỏ ({m.config.d_model} chiều) train từ đầu trên dữ liệu tổng hợp, {m.config.seeds.length} seed × {m.config.n_eval} mẫu/ô. Train tới {kfmt(Math.max(...m.config.train_lens))}, đánh giá tới {kfmt(maxL)}. Needle luôn ngoài cửa sổ attention, nên chỉ bộ nhớ dài hạn mang được nó tới câu hỏi. Đây là bằng chứng cơ chế, không tái hiện con số của paper.</p></div><span className="truth-tag">LOG KAGGLE</span></div>
  <div className="panel chart-panel"><div className="panel-title"><div><h2>Exact match theo độ dài chuỗi</h2><small>{TASK_LABEL[task]} · trung bình qua seed</small></div><div className="seg-tabs push">{tasks.map(t=><button key={t} className={t===task?'active':''} onClick={()=>setTask(t)}>{t.toUpperCase()}</button>)}</div></div>
   <Chart data={data} xKey="L" dark={dark} xLabel={kfmt} lines={variants.map(v=>({key:v,label:VAR_LABEL[v]||v,color:VAR_COLOR[v]||'var(--muted)',bold:v==='titans'}))}/></div>
  <div className="kaggle-grid">
   <div className="panel table-panel"><h2>Ablation (giống bảng 4 của paper)</h2><div className="table-wrap"><table><thead><tr><th>Biến thể</th><th>TB mọi ô</th><th>Ngoài độ dài train</th></tr></thead><tbody>{m.ablation.map((a:Any)=><tr key={a.variant}><td>{VAR_LABEL[a.variant]||a.variant}</td><td>{pct(a.mean_acc)}</td><td>{pct(a.mean_acc_beyond_train)}</td></tr>)}</tbody></table></div></div>
   <div className="panel table-panel"><h2>Titans − biến thể khác ở {kfmt(maxL)}</h2><div className="table-wrap"><table><thead><tr><th>So với</th>{tasks.map(t=><th key={t}>{t.toUpperCase()}</th>)}</tr></thead><tbody>{variants.filter(v=>v!=='titans').map(v=><tr key={v}><td>{VAR_LABEL[v]||v}</td>{tasks.map(t=>{const p=m.paired_vs_titans.find((r:Any)=>r.other===v&&r.task===t&&r.length===maxL);const sig=p&&(p.ci95[0]>0||p.ci95[1]<0);return <td key={t} title={p?`CI 95%: ${ci(p.ci95)}`:''} style={{color:sig?(p.diff>0?'var(--correct)':'var(--incorrect)'):undefined}}>{p?`${p.diff>=0?'+':''}${(p.diff*100).toFixed(1)}`:'—'}</td>})}</tr>)}</tbody></table></div><p className="note">Điểm phần trăm, so theo cặp trên cùng mẫu test. Có màu khi CI 95% không chứa 0. Rê chuột để xem CI.</p></div>
  </div>
  {m.gating&&<div className="panel table-panel"><h2>Bộ nhớ ghi mạnh hơn ở needle?</h2><p className="note">Trung bình trên token needle so với token haystack. θ là tốc độ ghi, α là hệ số quên theo chunk, surprise là loss liên kết.</p><div className="table-wrap"><table><thead><tr><th>Mô hình · tác vụ</th><th>θ needle</th><th>θ haystack</th><th>surprise needle</th><th>surprise haystack</th><th>α needle</th><th>α haystack</th></tr></thead><tbody>{Object.entries(m.gating).map(([k,g]:[string,Any])=><tr key={k}><td>{k}</td><td>{g.lr?.needle?.toPrecision(3)??'—'}</td><td>{g.lr?.haystack?.toPrecision(3)??'—'}</td><td>{g.surprise?.needle?.toPrecision(3)??'—'}</td><td>{g.surprise?.haystack?.toPrecision(3)??'—'}</td><td>{g.decay?.needle?.toPrecision(3)??'—'}</td><td>{g.decay?.haystack?.toPrecision(3)??'—'}</td></tr>)}</tbody></table></div></div>}
  {tr&&<div className="panel chart-panel table-panel"><div className="panel-title"><div><h2>Trace theo token · Titans, tác vụ N, {kfmt(tr.L)}</h2><small>Vùng tô là needle. θ_t và surprise do bộ nhớ đã train tạo ra khi đọc chuỗi.</small></div></div><div className="chart-area"><ResponsiveContainer width="100%" height="100%"><LineChart data={traceData} margin={{top:8,right:12,left:-8,bottom:4}}><CartesianGrid stroke={dark?'#293538':'#dce5de'} vertical={false}/><XAxis dataKey="i" stroke={dark?'#79898a':'#687a72'} fontSize={10}/><YAxis yAxisId="a" stroke={dark?'#79898a':'#687a72'} fontSize={10}/><YAxis yAxisId="b" orientation="right" stroke={dark?'#79898a':'#687a72'} fontSize={10}/><Tooltip contentStyle={{background:dark?'#172123':'#fff',fontSize:11}}/><Legend wrapperStyle={{fontSize:10}}/>{spans.map(([a,b])=><ReferenceArea key={a} yAxisId="a" x1={a} x2={b} fill="var(--chart-full)" fillOpacity={0.25}/>)}<Line yAxisId="a" dataKey="lr" name="θ_t (tốc độ ghi)" stroke="var(--chart-titans)" dot={false} isAnimationActive={false}/><Line yAxisId="b" dataKey="surprise" name="surprise" stroke="var(--chart-ttt)" dot={false} strokeWidth={1} isAnimationActive={false}/></LineChart></ResponsiveContainer></div></div>}
 </>;
}

function Qwen({q,dark}:{q:Any;dark:boolean}){
 const [metric,setMetric]=useState<'top1'|'em'>('em');
 const ref=q.titans||q.ttt_linear;const dists:number[]=ref.setup.distances;const tasks:string[]=ref.setup.tasks;
 const row=(src:Any,mode:string,d:number,task='all')=>src?.summary?.find((r:Any)=>r.mode===mode&&r.d===d&&r.task===task);
 const series:{key:string;src:Any;mode:string}[]=[{key:'window',src:ref,mode:'window'},{key:'full',src:ref,mode:'full'}];
 if(q.titans)series.push({key:'titans_v3',src:q.titans,mode:'v3_mean'});
 if(q.ttt_linear)series.push({key:'ttt_v3',src:q.ttt_linear,mode:'v3_mean'});
 if(q.titans?.modes?.includes('titans_v1'))series.push({key:'titans_v1',src:q.titans,mode:'titans_v1'});
 const data=dists.map(d=>Object.fromEntries([['d',d],...series.map(s=>[s.key,row(s.src,s.mode,d)?.[metric]])]));
 const dMax=dists[dists.length-1];
 const ex=q.titans?.example_case||q.ttt_linear?.example_case;
 return <>
  <div className="kaggle-grid">{(['titans','ttt_linear'] as const).map(k=>{const e=q[k];const g=e?.retrieval_gate;return <div className="panel kaggle-card" key={k}><div className="eyebrow">{k==='titans'?'TITANS V3':'TTT-LINEAR V3'}</div><h2>{e?(g.passed?'Cổng truy xuất: ĐẠT':'Cổng truy xuất: CHƯA ĐẠT'):'Chưa có kết quả'}</h2>{e?<><div className="kaggle-values"><div><span>Top-1 − window (d≥2)</span><b>{g.diff>=0?'+':''}{(g.diff*100).toFixed(1)} đ%</b></div><div><span>CI 95%</span><b>{(g.ci95[0]*100).toFixed(1)} … {(g.ci95[1]*100).toFixed(1)}</b></div><div><span>Exact − window</span><b>{e.exact_match_gate.diff>=0?'+':''}{(e.exact_match_gate.diff*100).toFixed(1)} đ%</b></div><div><span>Seed</span><b>{e.setup.train_seeds.join(', ')}</b></div></div><p>{e.setup.n_test_per_cell} mẫu/ô × {tasks.length} tác vụ × {dists.length} khoảng cách. Checkpoint chọn theo validation (d≥2), bước {Object.values(e.train).map((t:Any)=>t.selected_step).join(' / ')}.{e.diagnostics?.alpha_mean!=null&&<> α trung bình {e.diagnostics.alpha_mean.toPrecision(2)}, ước lượng giữ lại sau {dMax} segment {pct(e.diagnostics.retention_by_d?.[String(dMax)])}.</>}</p></>:<p>Chạy notebook <code>{k==='titans'?'titans':'ttt'}_qwen_sniah_v3</code> rồi chép <code>eval_{k}_v3.json</code> vào <code>docs/</code>.</p>}</div>})}</div>
  <div className="panel chart-panel"><div className="panel-title"><div><h2>{metric==='em'?'Exact match khi sinh (RULER)':'Top-1 trong 4 ứng viên'} theo khoảng cách</h2><small>Gộp 4 tác vụ · khóa chưa thấy khi train · v3 = trung bình các seed</small></div><div className="seg-tabs push"><button className={metric==='em'?'active':''} onClick={()=>setMetric('em')}>Exact match</button><button className={metric==='top1'?'active':''} onClick={()=>setMetric('top1')}>Top-1</button></div></div>
   <Chart data={data} xKey="d" dark={dark} xLabel={(d)=>`${d} seg`} lines={series.map(s=>({key:s.key,label:MODE_LABEL[s.key],color:MODE_COLOR[s.key],bold:s.key.endsWith('v3')}))}/></div>
  <div className="panel table-panel"><h2>Theo tác vụ ở khoảng cách {dMax} segment · {metric==='em'?'exact match':'top-1'}</h2><div className="table-wrap"><table><thead><tr><th>Tác vụ</th>{series.map(s=><th key={s.key}>{MODE_LABEL[s.key]}</th>)}</tr></thead><tbody>{tasks.map(t=><tr key={t}><td>{TASK_LABEL[t]||t}</td>{series.map(s=>{const r=row(s.src,s.mode,dMax,t);return <td key={s.key} title={r?`CI 95%: ${ci(r[metric+'_ci95'])} · n=${r.n}`:''}>{pct(r?.[metric])}</td>})}</tr>)}</tbody></table></div></div>
  {ex&&<div className="panel table-panel"><h2>Ví dụ từ tập test · {ex.task.toUpperCase()}, {ex.d} segment</h2><p className="note">Câu hỏi: <b>{ex.prompt}</b> · đáp án đúng <b>{ex.gold}</b> · ứng viên {ex.candidates.join(', ')}</p><div className="table-wrap"><table><thead><tr><th>Mode</th><th>Hạng đáp án đúng</th><th>Sinh tham lam</th><th>Exact</th></tr></thead><tbody>{ex.results.map((r:Any)=><tr key={r.mode}><td>{r.mode}</td><td>#{r.rank}</td><td>{r.gen||'∅'}</td><td style={{color:r.em?'var(--correct)':'var(--incorrect)'}}>{r.em?'✓':'✗'}</td></tr>)}</tbody></table></div></div>}
 </>;
}

const TEST_LABEL:Record<string,[string,string]>={capacity:['Phép thử 1 · Dung lượng (MQAR)','Số cặp khóa–giá trị trong chuỗi'],real_text:['Phép thử 2 · Haystack văn bản thật','Độ dài chuỗi'],overwrite:['Phép thử 3 · Ghi đè, hỏi giá trị mới nhất','Số lần gán lại mỗi khóa']};
function A2({m,dark}:{m:Any;dark:boolean}){
 const variants:string[]=m.variants;
 const cell=(v:string,task:string,L:number,p:number)=>m.results.find((r:Any)=>r.variant===v&&r.task===task&&r.length===L&&r.param===p);
 const cells:Any[]=m.config.eval_cells;
 const capL=cells.find((c:Any)=>c[0]==='mqar')?.[1];const ovL=Math.max(...cells.filter((c:Any)=>c[0]==='overwrite').map((c:Any)=>c[1]));
 const series:Record<string,{x:string;data:Any[]}>={
  capacity:{x:'p',data:cells.filter((c:Any)=>c[0]==='mqar').map((c:Any)=>Object.fromEntries([['p',c[2]],...variants.map(v=>[v,cell(v,'mqar',c[1],c[2])?.acc])]))},
  real_text:{x:'L',data:cells.filter((c:Any)=>c[0]==='niah').map((c:Any)=>Object.fromEntries([['L',c[1]],...variants.map(v=>[v,cell(v,'niah',c[1],c[2])?.acc])]))},
  overwrite:{x:'p',data:cells.filter((c:Any)=>c[0]==='overwrite'&&c[1]===ovL).map((c:Any)=>Object.fromEntries([['p',c[2]],...variants.map(v=>[v,cell(v,'overwrite',c[1],c[2])?.acc])]))},
 };
 // Biến thể có lượt train lỗi hoặc chưa học (cùng tiêu chí với merge_a2.py): chỉ những biến thể này không dùng để kết luận
 const bad=new Set(Object.entries(m.health||{}).filter(([,per]:[string,Any])=>per.some((h:Any)=>h.effective_steps<0.9*m.config.train_steps||h.dropped_lens.length>0||!(h.final_loss<0.9*Math.log(10)))).map(([v])=>v));
 const lab=(v:string)=>(VAR_LABEL[v]||v)+(bad.has(v)?' (chưa học)':'');
 const lines=variants.map(v=>({key:v,label:lab(v),color:VAR_COLOR[v]||'var(--muted)',bold:v==='titans'}));
 const vname=(xs:string[])=>xs.length?xs.map(lab).join(', '):'—';
 return <>
  <div className="truth"><Info size={18}/><div><b>{m.source}</b><p>Cùng kiến trúc SWA → Memory → SWA như Bước A nhưng công bằng hơn: Titans cập nhật bộ nhớ mỗi {m.config.mem_batch} token (TTT là {m.config.mem_chunk}), dim_head {m.config.d_model/m.config.heads}, train {m.config.train_steps} bước tới {kfmt(Math.max(...m.config.train_lens))}. {m.seeds.length} seed × {m.config.n_eval} mẫu/ô. Haystack là Wikipedia tiếng Việt thật ({m.config.nword-1} từ thường gặp nhất).</p></div><span className="truth-tag">LOG KAGGLE</span></div>
  {m.warnings?.length>0&&<div className="mock"><Info size={17}/><div><b>{bad.size>0&&bad.size<variants.filter(v=>v!=='swa_only').length?`CẢNH BÁO RIÊNG CHO: ${[...bad].map(v=>VAR_LABEL[v]||v).join(', ').toUpperCase()}`:'KẾT QUẢ CHƯA ĐỦ ĐIỀU KIỆN SO SÁNH'}</b><ul style={{margin:'6px 0 0',paddingLeft:18}}>{m.warnings.map((w:string)=><li key={w}>{w}</li>)}</ul>{bad.size>0&&<p style={{margin:'6px 0 0'}}>Chỉ các biến thể trên bị ảnh hưởng; chúng được ghi "(chưa học)" ở các bảng và biểu đồ bên dưới. So sánh giữa các biến thể còn lại vẫn hợp lệ.</p>}</div></div>}
  {m.health&&<div className="panel table-panel"><h2>Sức khỏe lượt train</h2><div className="table-wrap"><table><thead><tr><th>Biến thể · seed</th><th>Bước hiệu dụng</th><th>Sự kiện OOM</th><th>Độ dài bị loại</th><th>Loss đáp án cuối</th></tr></thead><tbody>{Object.entries(m.health).flatMap(([v,per]:[string,Any])=>per.map((h:Any)=><tr key={v+h.seed}><td>{lab(v)} · {h.seed}</td><td>{h.effective_steps}/{m.config.train_steps}</td><td>{h.oom_events}</td><td>{h.dropped_lens.length?h.dropped_lens.join(', '):'—'}</td><td>{h.final_loss.toFixed(2)}</td></tr>))}</tbody></table></div><p className="note">Loss quanh 2,30 nghĩa là mô hình chỉ đoán ngẫu nhiên từng chữ số, tức chưa học được phép thử. Khi đó kết quả bên dưới không nói gì về cơ chế.</p></div>}
  <div className="kaggle-grid">{Object.entries(m.verdicts).map(([t,v]:[string,Any])=><div className="panel kaggle-card" key={t}><div className="eyebrow">{TEST_LABEL[t]?.[0].toUpperCase()}</div><h2>Titans {pct(v.titans_acc)} ở ô khó nhất</h2><p>Ô {v.cell.join(' · ')}. Hơn có ý nghĩa: <strong>{vname(v.beats)}</strong>. Thua có ý nghĩa: <strong>{vname(v.loses_to)}</strong>. Không phân biệt được: {vname(v.ties)}.</p></div>)}</div>
  {m.paired_vs_ttt?.length>0&&<div className="panel table-panel"><h2>Các biến thể − TTT-Linear</h2><div className="table-wrap"><table><thead><tr><th>Biến thể</th>{cells.map((c:Any)=><th key={c.join()}>{c[0]} {kfmt(c[1])}{c[0]!=='niah'?` · ${c[2]}`:''}</th>)}</tr></thead><tbody>{variants.filter(v=>m.paired_vs_ttt.some((p:Any)=>p.variant===v)).map(v=><tr key={v}><td>{lab(v)}</td>{cells.map((c:Any)=>{const p=m.paired_vs_ttt.find((r:Any)=>r.variant===v&&r.task===c[0]&&r.length===c[1]&&r.param===c[2]);const sig=p&&(p.ci95[0]>0||p.ci95[1]<0);return <td key={c.join()} title={p?`CI 95%: ${ci(p.ci95)}`:''} style={{color:sig?(p.diff>0?'var(--correct)':'var(--incorrect)'):undefined}}>{p?`${p.diff>=0?'+':''}${(p.diff*100).toFixed(0)}`:'—'}</td>})}</tr>)}</tbody></table></div><p className="note">Điểm phần trăm, so theo cặp trên cùng mẫu test. Xanh: biến thể hơn TTT-Linear (CI 95% trên 0); đỏ: TTT-Linear hơn; không màu: không phân biệt được. Các biến thể "cắt norm cứng" thay softclamp gradient của titans-pytorch bằng cắt norm chuẩn.</p></div>}
  {(['capacity','real_text','overwrite'] as const).map(t=><div className="panel chart-panel table-panel" key={t}><div className="panel-title"><div><h2>{TEST_LABEL[t][0]}</h2><small>{TEST_LABEL[t][1]}{t==='capacity'?` · chuỗi ${kfmt(capL)}`:t==='overwrite'?` · chuỗi ${kfmt(ovL)}`:''} · exact match, trung bình seed</small></div></div><Chart data={series[t].data} xKey={series[t].x} dark={dark} xLabel={t==='real_text'?kfmt:(x)=>String(x)} lines={lines}/></div>)}
  <div className="panel table-panel"><h2>Ghi đè: đúng giá trị mới nhất / trả giá trị cũ (stale)</h2><div className="table-wrap"><table><thead><tr><th>Biến thể</th>{cells.filter((c:Any)=>c[0]==='overwrite').map((c:Any)=><th key={c.join()}>{kfmt(c[1])} · U={c[2]}</th>)}</tr></thead><tbody>{variants.map(v=><tr key={v}><td>{lab(v)}</td>{cells.filter((c:Any)=>c[0]==='overwrite').map((c:Any)=>{const r=cell(v,'overwrite',c[1],c[2]);return <td key={c.join()}>{pct(r?.acc)} / {pct(r?.stale)}</td>})}</tr>)}</tbody></table></div><p className="note">Stale cao nghĩa là mô hình nhớ khóa nhưng không xóa được giá trị cũ. Đây là đúng tình huống mà cơ chế quên của Titans được thiết kế để xử lý.</p></div>
  {Object.keys(m.gating||{}).length>0&&<div className="panel table-panel"><h2>Ghi chọn lọc trên văn bản thật</h2><div className="table-wrap"><table><thead><tr><th>Mô hình · phép thử</th><th>θ record</th><th>θ haystack</th><th>surprise record</th><th>surprise haystack</th><th>α record</th><th>α haystack</th></tr></thead><tbody>{Object.entries(m.gating).map(([k,g]:[string,Any])=><tr key={k}><td>{k}</td><td>{g.lr?.record?.toPrecision(3)??'—'}</td><td>{g.lr?.haystack?.toPrecision(3)??'—'}</td><td>{g.surprise?.record?.toPrecision(3)??'—'}</td><td>{g.surprise?.haystack?.toPrecision(3)??'—'}</td><td>{g.decay?.record?.toPrecision(3)??'—'}</td><td>{g.decay?.haystack?.toPrecision(3)??'—'}</td></tr>)}</tbody></table></div></div>}
 </>;
}

// Bài dung lượng công bằng (notebooks/src/capacity_fair.py): Titans vs TTT cùng ngân sách tham số bộ nhớ P.
const isDeep=(m:Any)=>m.family==='ttt'?m.kind==='mlp':m.depth===2;
function Capacity({c,dark}:{c:Any;dark:boolean}){
 const budgets=[...new Set(Object.values(c.models).map((m:Any)=>m.P as number))].sort((a,b)=>a-b);
 const epochs=[...new Set(c.results.map((r:Any)=>r.epochs as number))].sort((a:any,b:any)=>a-b) as number[];
 const [P,setP]=useState<number>(budgets[budgets.length-1]);const [E,setE]=useState<number>(epochs[0]);
 const ns=[...new Set(c.results.map((r:Any)=>r.n as number))].sort((a:any,b:any)=>a-b) as number[];
 const names=Object.keys(c.models).filter(k=>c.models[k].P===P);
 const row=(m:string,n:number)=>c.results.find((r:Any)=>r.model===m&&r.n===n&&r.epochs===E);
 const color=(m:string)=>c.models[m].family==='titans'?(isDeep(c.models[m])?'var(--chart-titans)':'var(--chart-a1)'):(isDeep(c.models[m])?'var(--chart-ttt)':'var(--chart-a2)');
 const data=ns.map(n=>Object.fromEntries([['n',n],...names.map(m=>[m,row(m,n)?.acc])]));
 // Cặp so sánh: cùng P, cùng loại bộ nhớ (tuyến tính / MLP)
 const pairs=names.filter(m=>c.models[m].family==='titans').map(t=>[t,names.find(o=>c.models[o].family==='ttt'&&isDeep(c.models[o])===isDeep(c.models[t]))]).filter(p=>p[1]) as string[][];
 const verdict=(a:Any,b:Any)=>{if(!a||!b)return 0;if(Math.min(...a.per_seed)>Math.max(...b.per_seed))return 1;if(Math.max(...a.per_seed)<Math.min(...b.per_seed))return -1;return 0};
 const hay:Any[]=c.haystack||[];
 const hayN=[...new Set(hay.map((h:Any)=>h.n as number))].sort((a:any,b:any)=>a-b) as number[];
 const ratios=[...new Set(hay.map((h:Any)=>h.hay_ratio as number))].sort((a:any,b:any)=>b-a) as number[];
 const fmtP=(x:number)=>x.toLocaleString('vi-VN');
 return <>
  <div className="panel"><p className="note">Ghi N cặp khoá–giá trị ngẫu nhiên (d = {c.D}) vào bộ nhớ rồi hỏi lại bằng khoá. Không có phép chiếu học được, không huấn luyện vòng ngoài: chỉ so luật cập nhật và kiến trúc bộ nhớ. TTT dùng block dual form của <code>ttt_core</code>, Titans dùng <code>NeuralMemory</code> của titans-pytorch, không cắt norm (như paper). Learning rate (và momentum với Titans) dò riêng cho từng phương pháp trên seed {c.tune_seed}; số báo cáo là trung bình seed {c.eval_seeds.join(', ')}. P là số tham số trạng thái bộ nhớ.</p></div>
  <div className="panel chart-panel"><div className="panel-title"><div><h2>Độ chính xác truy xuất theo số cặp N</h2><small>P = {fmtP(P)} tham số · ghi {E} lượt · đoán mò = 1/N</small></div><div className="seg-tabs push">{budgets.map(b=><button key={b} className={b===P?'active':''} onClick={()=>setP(b)}>P={fmtP(b)}</button>)}{epochs.map(e=><button key={'e'+e} className={e===E?'active':''} onClick={()=>setE(e)}>{e} lượt</button>)}</div></div>
   <Chart data={data} xKey="n" dark={dark} xLabel={(x)=>String(x)} lines={names.map(m=>({key:m,label:m,color:color(m),bold:c.models[m].family==='titans'}))}/></div>
  <div className="panel table-panel"><h2>Titans − TTT cùng ngân sách, cùng loại bộ nhớ · {E} lượt</h2><div className="table-wrap"><table><thead><tr><th>Cặp so sánh</th>{ns.map(n=><th key={n}>N={n}</th>)}</tr></thead><tbody>{pairs.map(([t,o])=><tr key={t}><td>{t} − {o}</td>{ns.map(n=>{const a=row(t,n),b=row(o,n);const v=verdict(a,b);return <td key={n} title={a&&b?`${t} ${pct(a.acc)} · ${o} ${pct(b.acc)}`:''} style={{color:v>0?'var(--correct)':v<0?'var(--incorrect)':undefined}}>{a&&b?`${a.acc-b.acc>=0?'+':''}${((a.acc-b.acc)*100).toFixed(0)}`:'—'}</td>})}</tr>)}</tbody></table></div><p className="note">Điểm phần trăm. Xanh: mọi seed của Titans cao hơn mọi seed của TTT; đỏ: ngược lại; không màu: các seed chồng lấn. Rê chuột để xem hai giá trị.</p></div>
  <div className="panel table-panel"><h2>Ảnh hưởng của cắt norm lên Titans · P={fmtP(P)}, {E} lượt</h2><div className="table-wrap"><table><thead><tr><th>Mô hình</th><th>Cách cắt norm</th>{ns.map(n=><th key={n}>N={n}</th>)}</tr></thead><tbody>{names.filter(m=>c.models[m].family==='titans').flatMap(m=>[['acc','không cắt (như paper)'],['acc_hard','cắt cứng 1,0'],['acc_soft','softclamp thư viện (A2)']].map(([k,l])=><tr key={m+k}><td>{m}</td><td>{l}</td>{ns.map(n=><td key={n}>{pct(row(m,n)?.[k])}</td>)}</tr>))}</tbody></table></div><p className="note">Dùng cùng lr và momentum tốt nhất của bản không cắt. Softclamp của titans-pytorch đẩy mọi gradient lên norm ít nhất một nửa ngưỡng, nên token được ghi với tốc độ rất nhỏ vẫn bị ghi mạnh.</p></div>
  {hay.length>0&&<div className="panel table-panel"><h2>Có haystack: record xen giữa {fmtP(hay[0].hay)} token rác · ghi 1 lượt</h2><div className="table-wrap"><table><thead><tr><th>Mô hình</th><th>P</th>{hayN.flatMap(n=>ratios.map(r=><th key={n+'-'+r}>N={n} · lr rác = {r===1?'lr record':`lr record / ${Math.round(1/r)}`}</th>))}</tr></thead><tbody>{Object.keys(c.models).map(m=><tr key={m}><td>{m}</td><td>{fmtP(c.models[m].P)}</td>{hayN.flatMap(n=>ratios.map(r=><td key={n+'-'+r}>{pct(hay.find((h:Any)=>h.model===m&&h.n===n&&h.hay_ratio===r)?.acc)}</td>))}</tr>)}</tbody></table></div><p className="note">lr rác nhỏ hơn mô phỏng một cổng ghi chọn lọc lý tưởng. Dùng lr và momentum tốt nhất của bài 1 lượt không haystack.</p></div>}
 </>;
}

// Ba kịch bản lý thuyết dự đoán Titans có lợi (notebooks/src/scenarios_fair.py)
const SCEN_LABEL:Record<string,[string,string]>={
 overwrite:['Ghi đè: khoá được gán lại nhiều lần','Hỏi giá trị mới nhất. Khai thác cơ chế quên α của Titans. Ô: số khoá × số lần gán.'],
 repeat:['Nhắc lại: mỗi sự kiện xuất hiện R lần','Khai thác dung lượng của bộ nhớ sâu. Ô: số sự kiện × số lần nhắc.'],
 cluster:['Cụm: khoá gần nhau','Khoá là 16 tâm cụm cộng nhiễu σ. Khai thác tính phi tuyến. Ô: số sự kiện, σ, số lần nhắc.']};
const cellName=(r:Any)=>r.u!=null?`${r.n} × ${r.u}`:r.sigma!=null?`${r.n} · σ=${String(r.sigma).replace('.',',')} · ×${r.r}`:`${r.n} × ${r.r}`;
const sameCell=(a:Any,b:Any)=>['n','r','u','sigma'].every(k=>a[k]===b[k]);
function Scenarios({s}:{s:Any}){
 const models=Object.keys(s.models);
 const scens=['overwrite','repeat','cluster'].filter(x=>s.results.some((r:Any)=>r.scenario===x));
 return <>
  <div className="panel"><p className="note">Cùng hạ tầng với bài dung lượng: TTT dùng dual form của <code>ttt_core</code>, Titans dùng <code>NeuralMemory</code> không cắt norm, so theo cặp cùng ngân sách tham số và cùng loại bộ nhớ. Siêu tham số dò riêng trên seed {s.tune_seed}; Titans dò thêm hệ số quên α ở kịch bản ghi đè. Vì <code>ttt_core</code> không có cơ chế quên, có thêm đối chứng <b>TTT + decay</b> (W ← (1 − α)·W sau mỗi lô 16 token, α dò cùng lưới). Kết quả là trung bình seed {s.eval_seeds.join(', ')}. Quy tắc thắng đặt trước: mọi seed của Titans cao hơn mọi seed của TTT.</p></div>
  {scens.map(sc=>{const rows=s.results.filter((r:Any)=>r.scenario===sc);const cells=rows.filter((r:Any)=>r.model===models[0]);const ms=models.filter(m=>rows.some((r:Any)=>r.model===m));
   const vs=s.verdicts.filter((v:Any)=>v.scenario===sc);const pairNames=[...new Set(vs.map((v:Any)=>v.titans+' − '+v.ttt))] as string[];
   return <div className="panel table-panel" key={sc}><h2>{SCEN_LABEL[sc]?.[0]||sc}</h2><p className="note">{SCEN_LABEL[sc]?.[1]}</p>
    <div className="table-wrap"><table><thead><tr><th>Ô</th>{ms.map(m=><th key={m}>{m}</th>)}</tr></thead><tbody>{cells.map((c:Any)=><tr key={cellName(c)}><td>{cellName(c)}</td>{ms.map(m=>{const r=rows.find((x:Any)=>x.model===m&&sameCell(x,c));return <td key={m} title={r?`seed: ${r.per_seed.map((x:number)=>pct(x)).join(' · ')}${r.acc_no_decay!=null?` · tắt quên: ${pct(r.acc_no_decay)}`:''}`:''}>{pct(r?.acc)}{r?.stale!=null&&<small> · cũ {pct(r.stale)}</small>}</td>})}</tr>)}</tbody></table></div>
    <div className="table-wrap"><table><thead><tr><th>Titans − TTT (đ%)</th>{cells.map((c:Any)=><th key={cellName(c)}>{cellName(c)}</th>)}</tr></thead><tbody>{pairNames.map(pn=><tr key={pn}><td>{pn}</td>{cells.map((c:Any)=>{const v=vs.find((x:Any)=>x.titans+' − '+x.ttt===pn&&sameCell(x.params,c));return <td key={cellName(c)} style={{color:v?.verdict>0?'var(--correct)':v?.verdict<0?'var(--incorrect)':undefined}}>{v?`${v.diff>=0?'+':''}${(v.diff*100).toFixed(0)}`:'—'}</td>})}</tr>)}</tbody></table></div>
    <p className="note">Xanh: mọi seed của Titans cao hơn mọi seed của TTT; đỏ: ngược lại; không màu: các seed chồng lấn.{sc==='overwrite'?' "cũ" là tỉ lệ trả về một giá trị cũ của chính khoá đó. Rê chuột để xem kết quả từng seed và kết quả khi tắt quên.':' Rê chuột lên ô ở bảng trên để xem từng seed.'}</p></div>})}
 </>;
}

export default function Evidence({data,dark}:{data:Any;dark:boolean}){
 return <>
  <div className="page-head"><div><div className="eyebrow">BẰNG CHỨNG · DẠNG DỮ LIỆU CỦA PAPER</div><h1>S-NIAH: Titans có giữ được needle?</h1><p>Bước A kiểm chứng cơ chế bộ nhớ (không Qwen). Bước B đo adapter v3 trên Qwen đóng băng. Mọi số đọc từ <code>docs/</code>, do notebook Kaggle sinh ra.</p></div><span className="source-pill">LOG KAGGLE</span></div>
  <div className="section-heading"><h2>Bước A · Cơ chế neural memory</h2><span>notebook titans_sniah_mechanism</span></div>
  {data?.mechanism?<Mechanism m={data.mechanism} trace={data.mechanism_trace} dark={dark}/>:<div className="panel"><p className="note">Chưa có <code>docs/sniah_results.json</code>. Chạy notebook Bước A trên Kaggle rồi chép output vào <code>docs/</code>.</p></div>}
  <div className="section-heading"><h2>Bước A2 · Các trường hợp Titans nên thắng</h2><span>notebook titans_sniah_a2 (2 phần)</span></div>
  {data?.mechanism_a2?<A2 m={data.mechanism_a2} dark={dark}/>:<div className="panel"><p className="note">Chưa có <code>docs/sniah_a2_results.json</code>. Chạy 2 kernel A2 rồi ghép bằng <code>python notebooks/merge_a2.py</code>.</p></div>}
  <div className="section-heading"><h2>Bài dung lượng công bằng · Titans vs TTT cùng ngân sách bộ nhớ</h2><span>notebooks/src/capacity_fair.py</span></div>
  {data?.capacity?<Capacity c={data.capacity} dark={dark}/>:<div className="panel"><p className="note">Chưa có <code>docs/capacity_fair.json</code>. Chạy <code>notebooks/src/capacity_fair.py</code> rồi chép output vào <code>docs/</code>.</p></div>}
  <div className="section-heading"><h2>Ba kịch bản Titans nên thắng · so công bằng với TTT</h2><span>notebooks/src/scenarios_fair.py</span></div>
  {data?.scenarios?<Scenarios s={data.scenarios}/>:<div className="panel"><p className="note">Chưa có <code>docs/scenarios_fair.json</code>. Chạy <code>notebooks/src/scenarios_fair.py</code> rồi chép output vào <code>docs/</code>.</p></div>}
  <div className="section-heading"><h2>Bước B · Adapter v3 trên Qwen2.5-0.5B</h2><span>notebook titans/ttt_qwen_sniah_v3</span></div>
  {data?.qwen?.titans||data?.qwen?.ttt_linear?<Qwen q={data.qwen} dark={dark}/>:<div className="panel"><p className="note">Chưa có <code>docs/eval_titans_v3.json</code> hoặc <code>docs/eval_ttt_linear_v3.json</code>.</p></div>}
 </>;
}
