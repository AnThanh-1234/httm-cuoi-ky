import {Fragment,useState,type ReactNode} from 'react';
import {ChevronDown,ChevronUp} from 'lucide-react';
import {Bar,BarChart,CartesianGrid,Legend,Line,LineChart,ResponsiveContainer,Tooltip,XAxis,YAxis} from 'recharts';

// Trang "So sánh Titans vs TTT": chỉ hiển thị bộ kết quả đã sửa lỗi softclamp (Bước A2 p5)
// và so sánh cơ chế công bằng (capacity_fair, scenarios_fair) từ /api/reference/sniah.
type Any=any;

const VAR_LABEL:Record<string,string>={
 titans_hc:'Titans thuần · cắt norm cứng',
 titans_mask_hc:'Titans · cổng ghi giám sát + cắt norm cứng',
 ttt_linear:'TTT-Linear',
};
const VAR_COLOR:Record<string,string>={
 titans_hc:'var(--chart-titans)',
 titans_mask_hc:'#3f9b6b',
 ttt_linear:'var(--chart-ttt)',
};
const SCEN_MODEL_COLOR:Record<string,string>={
 'Titans MLP e4 (A2)':'var(--chart-titans)',
 'TTT-MLP h256':'var(--chart-ttt)',
 'TTT-MLP h256 + decay':'#c9a227',
 'Titans tuyến tính':'#3f9b6b',
 'TTT-Linear':'var(--chart-window)',
 'TTT-Linear + decay':'var(--chart-full)',
};

const pct=(x:number|null|undefined)=>x==null||Number.isNaN(x)?'—':(x*100).toLocaleString('vi-VN',{maximumFractionDigits:1})+'%';
const ci=(c?:number[])=>c?`${pct(c[0])} – ${pct(c[1])}`:'—';
const kfmt=(L:number)=>L>=1024?`${L/1024}K`:String(L);

type StepItem={title:string;desc:string};
type DetailSpec={arch:ReactNode;data:ReactNode;steps:StepItem[];verdict:ReactNode;extra?:ReactNode};

function ChartDetails({detail}:{detail:DetailSpec}){
 const [open,setOpen]=useState(false);
 return <div style={{marginTop:14,paddingTop:12,borderTop:'1px solid var(--line)'}}>
  <button className="detail-toggle" onClick={()=>setOpen(o=>!o)} aria-expanded={open}>
   {open?<ChevronUp size={15}/>:<ChevronDown size={15}/>} {open?'Ẩn chi tiết biểu đồ':'Chi tiết cấu trúc, dữ liệu & quy trình test'}
  </button>
  {open&&<div className="detail-box" style={{margin:'12px 0 0'}}>
   <div className="detail-grid">
    <div className="detail-item"><b>1. Cấu trúc model / memory gắn vào thế nào</b><p>{detail.arch}</p></div>
    <div className="detail-item"><b>2. Dữ liệu (Data) sử dụng</b><p>{detail.data}</p></div>
    <div className="detail-item full-span">
     <b>3. Quy trình test tuần tự để ra kết quả</b>
     <div className="step-flow">
      {detail.steps.map((st,idx)=><Fragment key={idx}>
       <div className="step-node">
        <span className="step-num">BƯỚC {idx+1}</span>
        <span className="step-title">{st.title}</span>
        <span className="step-desc">{st.desc}</span>
       </div>
       {idx<detail.steps.length-1&&<div className="step-arrow" aria-hidden="true">→</div>}
      </Fragment>)}
     </div>
    </div>
    <div className="detail-item full-span"><b>4. Nhận xét kết quả</b><p>{detail.verdict}</p></div>
   </div>
   {detail.extra}
  </div>}
 </div>;
}

function Chart({data,xKey,lines,dark,yMax=1,xLabel}:{data:Any[];xKey:string;lines:{key:string;label:string;color:string;bold?:boolean}[];dark:boolean;yMax?:number;xLabel:(v:Any)=>string}){
 const grid=dark?'#293538':'#dce5de',axis=dark?'#79898a':'#687a72';
 return <div className="chart-area"><ResponsiveContainer width="100%" height="100%"><LineChart data={data} margin={{top:8,right:12,left:-8,bottom:4}}><CartesianGrid stroke={grid} vertical={false}/><XAxis dataKey={xKey} stroke={axis} tickFormatter={xLabel} fontSize={10}/><YAxis domain={[0,yMax]} stroke={axis} tickFormatter={(v)=>`${Math.round(v*100)}%`} fontSize={10}/><Tooltip formatter={(v:Any)=>pct(Number(v))} labelFormatter={xLabel} contentStyle={{background:dark?'#172123':'#fff',border:`1px solid ${dark?'#344447':'#d6e0d8'}`,fontSize:11}}/><Legend wrapperStyle={{fontSize:10}}/>{lines.map(l=><Line key={l.key} dataKey={l.key} name={l.label} stroke={l.color} strokeWidth={l.bold?2.8:1.8} dot={{r:l.bold?3.5:2.5}} isAnimationActive={false}/>)}</LineChart></ResponsiveContainer></div>;
}

const TEST_LABEL:Record<string,[string,string]>={
 real_text:['Haystack văn bản Wikipedia tiếng Việt (NIAH)','Độ dài chuỗi (token) · exact match'],
 capacity:['Dung lượng trên văn bản thật (MQAR)','Số cặp khóa–giá trị trong chuỗi'],
 overwrite:['Ghi đè, hỏi giá trị mới nhất (Overwrite)','Số lần gán lại mỗi khóa'],
};

function A2({m,dark}:{m:Any;dark:boolean}){
 const focusOrder=['titans_hc','titans_mask_hc','ttt_linear'];
 const variants=focusOrder.filter(v=>(m.variants||[]).includes(v));
 const cell=(v:string,task:string,L:number,p:number)=>m.results.find((r:Any)=>r.variant===v&&r.task===task&&r.length===L&&r.param===p);
 const cells:Any[]=m.config.eval_cells;
 const capL=cells.find((c:Any)=>c[0]==='mqar')?.[1];
 const ovL=Math.max(...cells.filter((c:Any)=>c[0]==='overwrite').map((c:Any)=>c[1]));
 const series:Record<string,{x:string;task:string;cells:Any[];data:Any[]}>={
  real_text:{x:'L',task:'niah',cells:cells.filter((c:Any)=>c[0]==='niah'),data:cells.filter((c:Any)=>c[0]==='niah').map((c:Any)=>Object.fromEntries([['L',c[1]],...variants.map(v=>[v,cell(v,'niah',c[1],c[2])?.acc])]))},
  capacity:{x:'p',task:'mqar',cells:cells.filter((c:Any)=>c[0]==='mqar'),data:cells.filter((c:Any)=>c[0]==='mqar').map((c:Any)=>Object.fromEntries([['p',c[2]],...variants.map(v=>[v,cell(v,'mqar',c[1],c[2])?.acc])]))},
  overwrite:{x:'p',task:'overwrite',cells:cells.filter((c:Any)=>c[0]==='overwrite'&&c[1]===ovL),data:cells.filter((c:Any)=>c[0]==='overwrite'&&c[1]===ovL).map((c:Any)=>Object.fromEntries([['p',c[2]],...variants.map(v=>[v,cell(v,'overwrite',c[1],c[2])?.acc])]))},
 };
 const lines=variants.map(v=>({
  key:v,
  label:VAR_LABEL[v]||v,
  color:VAR_COLOR[v]||'var(--muted)',
  bold:v==='titans_hc'||v==='titans_mask_hc',
 }));
 const a2Arch=<>Khung tối giản gần kiểu MAL: <code>SWA(cửa sổ 64 token, RoPE) → Memory Layer → SWA(64)</code>, <code>d_model = 128</code>, 4 heads, không dùng persistent memory (Titans: 0,99M tham số; TTT-Linear: 0,90M tham số). <b>Titans</b> dùng <code>NeuralMemory</code> (MLP 2 lớp expansion 4, có momentum, hệ số quên α, tốc độ ghi θ, đã đổi softclamp sang cắt norm cứng 1,0). <b>TTT-Linear</b> dùng ma trận tuyến tính cập nhật bằng dual form (<code>ttt_core.py</code>).</>;
 const pairedTable=(subCells:Any[])=>m.paired_vs_ttt?.length>0&&<div className="table-wrap"><table><thead><tr><th>Biến thể − TTT-Linear (đ%)</th>{subCells.map((c:Any)=><th key={c.join()}>{c[0]==='niah'?kfmt(c[1]):`${kfmt(c[1])} · ${c[2]}`}</th>)}</tr></thead><tbody>{variants.filter(v=>m.paired_vs_ttt.some((p:Any)=>p.variant===v)).map(v=><tr key={v}><td>{VAR_LABEL[v]||v}</td>{subCells.map((c:Any)=>{const p=m.paired_vs_ttt.find((r:Any)=>r.variant===v&&r.task===c[0]&&r.length===c[1]&&r.param===c[2]);const sig=p&&(p.ci95[0]>0||p.ci95[1]<0);return <td key={c.join()} title={p?`CI 95%: ${ci(p.ci95)}`:''} style={{color:sig?(p.diff>0?'var(--correct)':'var(--incorrect)'):undefined}}>{p?`${p.diff>=0?'+':''}${(p.diff*100).toFixed(0)}`:'—'}</td>})}</tr>)}</tbody></table></div>;
 const detailByTest:Record<'real_text'|'capacity'|'overwrite',DetailSpec>={
  real_text:{
   arch:a2Arch,
   data:<>Haystack là <b>văn bản Wikipedia tiếng Việt thật</b> dài từ <b>1K đến 16K token</b>, chèn 1 sự kiện khóa–giá trị (needle) vào giữa văn bản. Train {m.config.train_steps} bước × 16.384 token, đánh giá {m.config.n_eval} mẫu/độ dài. Nguồn: <code>result/sniah-a2/v4/p5/titans-sniah-a2-p5.log</code>.</>,
   steps:[
    {title:'Tạo ngữ cảnh L token',desc:'Ghép văn bản Wikipedia TV dài 1K–16K token và chèn 1 câu sự kiện mục tiêu (needle) ngoài cửa sổ 64 token cuối.'},
    {title:'Nạp tuần tự theo lô',desc:'Đưa lần lượt từng lô token qua bộ nhớ: TTT cập nhật mỗi 16 token, Titans tính θ/α/momentum mỗi 16 và cập nhật mỗi 32 token.'},
    {title:'Thêm prompt câu hỏi',desc:'Đặt câu hỏi truy xuất ở cuối chuỗi; vì needle đã trôi khỏi SWA(64), mô hình buộc phải đọc lại từ trọng số bộ nhớ.'},
    {title:'Chấm Exact Match',desc:'So sánh chuỗi đáp án mô hình sinh ra với đáp án đúng (100 mẫu/độ dài) và tính khoảng tin cậy CI 95% theo cặp.'},
   ],
   verdict:<><b>Titans thuần (+ cắt norm cứng)</b> đạt <b>50–72%</b> trên mọi độ dài 1K–16K (so với 0% trước khi sửa lỗi softclamp). Bản <b>Titans + cổng ghi có giám sát</b> đạt <b>67–78%</b>, ngang TTT-Linear ở 4/5 độ dài và nhỉnh hơn ở 16K (<b>71% vs 65%</b>, CI −5 đến +17). <i>Lưu ý</i>: bản giám sát dùng thêm <code>write_mask_loss</code> lúc train.</>,
   extra:pairedTable(series.real_text.cells),
  },
  capacity:{
   arch:a2Arch,
   data:<>Chuỗi dài <b>{kfmt(capL)} token</b> nền Wikipedia tiếng Việt, chèn đồng thời từ <b>8 đến 512 cặp khóa–giá trị</b> (bài toán MQAR — Multi-Query Associative Recall). Đánh giá {m.config.n_eval} mẫu mỗi mức dung lượng. Nguồn: <code>result/sniah-a2/v4/p5/titans-sniah-a2-p5.log</code>.</>,
   steps:[
    {title:'Chèn N cặp vào 8K token',desc:'Phân tán đồng thời N cặp khóa–giá trị (8 → 512) vào giữa văn bản Wikipedia tiếng Việt dài 8K token.'},
    {title:'Nén vào bộ nhớ theo lô',desc:'Đưa lần lượt từng lô token (TTT: 16, Titans: 32) để nén toàn bộ N sự kiện vào trạng thái bộ nhớ dung lượng cố định.'},
    {title:'Thêm prompt hỏi ngẫu nhiên',desc:'Gắn câu hỏi truy xuất cho 1 khóa bất kỳ trong N khóa đã nạp ở cuối chuỗi.'},
    {title:'Chấm Exact Match',desc:'Đo tỉ lệ mô hình sinh chính xác toàn bộ giá trị tương ứng với khóa được hỏi.'},
   ],
   verdict:<>Ở mức dễ nhất (8 cặp), TTT-Linear đạt 12,1% còn Titans thuần đạt 9,0% và bản giám sát đạt 8,5%. Từ 32 cặp trở lên trong văn bản thật 8K ở quy mô model nhỏ (d_model=128), cả hai phương pháp đều bão hòa và ngang nhau (CI 95% chứa 0).</>,
   extra:pairedTable(series.capacity.cells),
  },
  overwrite:{
   arch:a2Arch,
   data:<>Chuỗi nền Wikipedia tiếng Việt dài <b>{kfmt(ovL)} token</b>, trong đó mỗi khóa bị <b>gán lại giá trị mới nhiều lần</b> (U lần cập nhật) xuyên suốt ngữ cảnh. Đánh giá {m.config.n_eval} mẫu/ô. Nguồn: <code>result/sniah-a2/v4/p5/titans-sniah-a2-p5.log</code>.</>,
   steps:[
    {title:'Tạo chuỗi ghi đè U lần',desc:'Trong ngữ cảnh 8K token Wikipedia TV, lặp lại cùng một khóa với các giá trị mới ghi đè giá trị cũ.'},
    {title:'Cập nhật & quên theo lô',desc:'Nạp lần lượt từng lô token qua lớp bộ nhớ; hệ số quên α giúp xóa dần giá trị cũ và ghi đè giá trị mới.'},
    {title:'Thêm prompt cuối chuỗi',desc:'Đặt câu hỏi yêu cầu trả về giá trị cập nhật mới nhất của khóa.'},
    {title:'Chấm Exact Match & Stale',desc:'Đo tỉ lệ đúng giá trị mới nhất và kiểm tra tỉ lệ trả nhầm giá trị cũ (stale).'},
   ],
   verdict:<><b>Titans thuần</b> đạt <b>6,5–22%</b> và bản giám sát đạt <b>5,5–23%</b>, <b>ngang bằng TTT-Linear (11–22%) ở 5/6 ô</b> ghi đè (chỉ thua ở 1 ô 8K × 16).</>,
   extra:pairedTable(series.overwrite.cells),
  },
 };
 return <>
  <div className="section-heading"><h2>1. Văn bản Wikipedia tiếng Việt (Bước A2 · bản sửa cắt norm cứng)</h2><span>titans-sniah-a2-p5.log</span></div>
  <div className="kaggle-grid">
   <div className="panel kaggle-card">
    <div className="eyebrow">TITANS THUẦN · ĐÃ SỬA LỖI</div>
    <h2>50% – 72% trên NIAH</h2>
    <p>Cắt norm cứng thay softclamp: Titans ghi nhớ được thật trên văn bản tiếng Việt dài 1K–16K, ngang TTT-Linear ở 8/15 ô.</p>
   </div>
   <div className="panel kaggle-card">
    <div className="eyebrow">TITANS + CỔNG GHI GIÁM SÁT</div>
    <h2>67% – 78% · 16K đạt 71%</h2>
    <p>Ngang TTT-Linear ở 12/15 ô; riêng NIAH 16K đạt <strong>71%</strong> so với <strong>65%</strong> của TTT-Linear (+6 điểm %).</p>
   </div>
  </div>
  {(['real_text','capacity','overwrite'] as const).map(t=><div className="panel chart-panel table-panel" key={t}>
   <div className="panel-title"><div><h2>{TEST_LABEL[t][0]}</h2><small>{TEST_LABEL[t][1]}{t==='capacity'?` · chuỗi ${kfmt(capL)}`:t==='overwrite'?` · chuỗi ${kfmt(ovL)}`:''}</small></div></div>
   <Chart data={series[t].data} xKey={series[t].x} dark={dark} xLabel={t==='real_text'?kfmt:(x)=>String(x)} lines={lines}/>
   <ChartDetails detail={detailByTest[t]}/>
  </div>)}
 </>;
}

const isDeep=(m:Any)=>m.family==='ttt'?m.kind==='mlp':m.depth===2;
function Capacity({c,dark}:{c:Any;dark:boolean}){
 const budgets=[...new Set(Object.values(c.models).map((m:Any)=>m.P as number))].sort((a,b)=>a-b);
 const epochs=[...new Set(c.results.map((r:Any)=>r.epochs as number))].sort((a:any,b:any)=>a-b) as number[];
 const [P,setP]=useState<number>(budgets[budgets.length-1]);
 const [E,setE]=useState<number>(epochs[0]);
 const ns=[...new Set(c.results.map((r:Any)=>r.n as number))].sort((a:any,b:any)=>a-b) as number[];
 const names=Object.keys(c.models).filter(k=>c.models[k].P===P);
 const row=(m:string,n:number)=>c.results.find((r:Any)=>r.model===m&&r.n===n&&r.epochs===E);
 const color=(m:string)=>c.models[m].family==='titans'?(isDeep(c.models[m])?'var(--chart-titans)':'#3f9b6b'):(isDeep(c.models[m])?'var(--chart-ttt)':'var(--chart-window)');
 const data=ns.map(n=>Object.fromEntries([['n',n],...names.map(m=>[m,row(m,n)?.acc])]));
 const pairs=names.filter(m=>c.models[m].family==='titans').map(t=>[t,names.find(o=>c.models[o].family==='ttt'&&isDeep(c.models[o])===isDeep(c.models[t]))]).filter(p=>p[1]) as string[][];
 const verdict=(a:Any,b:Any)=>{if(!a||!b)return 0;if(Math.min(...a.per_seed)>Math.max(...b.per_seed))return 1;if(Math.max(...a.per_seed)<Math.min(...b.per_seed))return -1;return 0};
 const fmtP=(x:number)=>x.toLocaleString('vi-VN');
 const detail:DetailSpec={
  arch:<>Thử nghiệm <b>lõi bộ nhớ thuần</b> (không backbone Qwen, không phép chiếu học được vòng ngoài) để so công bằng cùng ngân sách tham số trạng thái <code>P</code>: <code>P = 32.768</code> cho bộ nhớ sâu MLP 2 lớp (Titans MLP vs TTT-MLP) và <code>P = 4.096</code> cho bộ nhớ tuyến tính. Titans dùng <code>NeuralMemory</code> không cắt norm (đúng paper); TTT dùng block dual form của <code>ttt_core</code>.</>,
  data:<>N cặp khóa–giá trị ngẫu nhiên (<code>N ∈ &#123;32, 64, 128, 256, 512, 1024&#125;</code>, số chiều <code>d = {c.D}</code>). Siêu tham số (lr, momentum) dò riêng cho từng bên trên seed {c.tune_seed}, đánh giá trung bình trên 3 seed ({c.eval_seeds.join(', ')}). Nguồn: <code>result/capacity-fair/run.log</code>.</>,
  steps:[
   {title:'Sinh N cặp (key, value)',desc:`Tạo N cặp vector ngẫu nhiên chiều d = ${c.D}, cùng ngân sách trạng thái P = ${fmtP(P)}.`},
   {title:`Nạp tuần tự ${E} lượt ghi`,desc:'Đưa lần lượt từng lô 16 cặp vào bộ nhớ để cập nhật trọng số nội bộ (Titans dùng gradient + momentum; TTT dùng dual form).'},
   {title:'Truy vấn từng key',desc:'Giữ nguyên trạng thái bộ nhớ sau khi nạp xong, lần lượt đưa từng key vào để đọc ra vector dự đoán.'},
   {title:'Chấm độ chính xác',desc:'Chọn value gần nhất trong N ứng viên (đoán mò = 1/N) và tính trung bình trên 3 seed.'},
  ],
  verdict:<>Cùng ngân sách <code>P = 32.768</code>, <b>Titans MLP vượt TTT-MLP rõ rệt ở mọi seed</b>: ghi 1 lượt đạt <b>91% vs 45%</b> (N=32) và <b>77% vs 28%</b> (N=64); ghi 4 lượt đạt <b>99% vs 89%</b> (N=256) và <b>95% vs 80%</b> (N=512). Ở bộ nhớ tuyến tính (<code>P = 4.096</code>), TTT-Linear lại vượt Titans tuyến tính (89% vs 32% ở N=64, 1 lượt).</>,
  extra:<div className="table-wrap"><table><thead><tr><th>Titans − TTT (đ% · {E} lượt)</th>{ns.map(n=><th key={n}>N={n}</th>)}</tr></thead><tbody>{pairs.map(([t,o])=><tr key={t}><td>{t} − {o}</td>{ns.map(n=>{const a=row(t,n),b=row(o,n);const v=verdict(a,b);return <td key={n} title={a&&b?`${t} ${pct(a.acc)} · ${o} ${pct(b.acc)}`:''} style={{color:v>0?'var(--correct)':v<0?'var(--incorrect)':undefined}}>{a&&b?`${a.acc-b.acc>=0?'+':''}${((a.acc-b.acc)*100).toFixed(0)}`:'—'}</td>})}</tr>)}</tbody></table></div>,
 };
 return <>
  <div className="section-heading"><h2>2. Dung lượng bộ nhớ cùng ngân sách tham số P</h2><span>capacity-fair/run.log</span></div>
  <div className="panel chart-panel table-panel">
   <div className="panel-title">
    <div><h2>Độ chính xác truy xuất theo số cặp khóa–giá trị N</h2><small>P = {fmtP(P)} tham số bộ nhớ · ghi {E} lượt · Titans MLP vượt TTT-MLP rõ rệt</small></div>
    <div className="seg-tabs push">{budgets.map(b=><button key={b} className={b===P?'active':''} onClick={()=>setP(b)}>P={fmtP(b)}</button>)}{epochs.map(e=><button key={'e'+e} className={e===E?'active':''} onClick={()=>setE(e)}>{e} lượt</button>)}</div>
   </div>
   <Chart data={data} xKey="n" dark={dark} xLabel={(x)=>String(x)} lines={names.map(m=>({key:m,label:m,color:color(m),bold:c.models[m].family==='titans'}))}/>
   <ChartDetails detail={detail}/>
  </div>
 </>;
}

const SCEN_META:Record<string,{title:string;sub:string;arch:string;data:string;steps:StepItem[];verdict:string}>={
 repeat:{
  title:'Kịch bản 1 · Sự kiện được nhắc lại (Repeat)',
  sub:'Mỗi sự kiện xuất hiện 3 lần ở vị trí ngẫu nhiên · Titans MLP vượt TTT-MLP tới +25 điểm %',
  arch:'Lõi bộ nhớ thuần không backbone: Titans MLP vs TTT-MLP (cùng P = 32.768) và Titans tuyến tính vs TTT-Linear (cùng P = 4.096). Titans dùng NeuralMemory không cắt norm, có momentum.',
  data:'128, 256, 512 và 1.024 cặp khóa–giá trị (d = 64); mỗi sự kiện xuất hiện lặp lại 3 lần ở các vị trí ngẫu nhiên trong chuỗi. Đánh giá trung bình trên 3 seed (1, 2, 3). Nguồn: result/scenarios-fair/run.log.',
  steps:[
   {title:'Trộn chuỗi 3×N sự kiện',desc:'Lặp mỗi cặp (key, value) đúng 3 lần rồi xáo trộn ngẫu nhiên thành một chuỗi dài.'},
   {title:'Nạp lần lượt theo lô 16',desc:'Đưa từng lô 16 cặp vào bộ nhớ để cập nhật trọng số tích lũy theo thời gian.'},
   {title:'Truy vấn từng khóa',desc:'Sau khi đọc hết chuỗi, đưa từng key vào bộ nhớ để lấy vector value dự đoán.'},
   {title:'Chấm & so theo seed',desc:'Tính tỉ lệ khớp đúng trong N ứng viên; chỉ tính thắng khi mọi seed cao hơn.'},
  ],
  verdict:'Titans MLP thắng TTT-MLP ở mọi mức (4/4 ô): 98% vs 85% (128), 88% vs 63% (256, +25 điểm %), 70% vs 48% (512, +22 điểm %), 48% vs 42% (1024). Ở bộ nhớ tuyến tính, TTT-Linear nhỉnh hơn nhẹ.',
 },
 overwrite:{
  title:'Kịch bản 2 · Ghi đè, hỏi giá trị mới nhất (Overwrite)',
  sub:'Khóa bị gán lại nhiều lần · Titans vượt TTT gốc tới +56 điểm % nhờ cơ chế quên α',
  arch:'So sánh Titans (có hệ số quên α) với TTT gốc (không có weight decay) và bổ sung đối chứng TTT + decay (W ← (1 − α)·W sau mỗi lô 16 token) cùng ngân sách tham số P.',
  data:'32, 64 và 256 khóa (d = 64), mỗi khóa bị gán lại giá trị mới 16 hoặc 64 lần xuyên suốt chuỗi. Dò siêu tham số (gồm α) trên seed 0, đánh giá trên seed 1–3. Nguồn: result/scenarios-fair/run.log.',
  steps:[
   {title:'Tạo chuỗi gán lại giá trị',desc:'Mỗi khóa xuất hiện 16 hoặc 64 lần trong chuỗi, mỗi lần đi kèm một giá trị mới.'},
   {title:'Ghi đè & quên theo lô 16',desc:'Nạp tuần tự theo lô 16 cặp; hệ số quên α (và đối chứng TTT+decay) xóa bớt giá trị cũ.'},
   {title:'Truy vấn giá trị mới nhất',desc:'Cuối chuỗi, đưa từng key vào hỏi lại với yêu cầu trả về đúng giá trị lần gán cuối.'},
   {title:'Chấm đúng & đo Stale',desc:'Tính tỉ lệ đúng giá trị mới nhất và tỉ lệ nhầm sang giá trị cũ (stale).'},
  ],
  verdict:'So với TTT gốc, Titans thắng 7/8 ô, vượt tới +56 điểm % (62% vs 6% ở 64×64). Tuy nhiên khi thêm weight decay vào TTT thì hai bên ngang nhau (7/8 ô ngang) — chứng tỏ ưu thế đến từ cơ chế quên nói chung, không riêng Titans.',
 },
 cluster:{
  title:'Kịch bản 3 · Khóa gần nhau theo cụm (Cluster)',
  sub:'16 tâm cụm + nhiễu σ · Titans MLP vượt TTT-MLP ở 3/4 ô (+6 đến +14 điểm %)',
  arch:'Lõi bộ nhớ thuần cùng ngân sách P: Titans MLP (phi tuyến 2 lớp) vs TTT-MLP (P = 32.768) và Titans tuyến tính vs TTT-Linear (P = 4.096).',
  data:'Các khóa được sinh gần nhau xung quanh 16 tâm cụm cộng nhiễu chuẩn σ (gây nhiễu giao thoa mạnh giữa các khóa cùng cụm). Đánh giá trên seed 1–3. Nguồn: result/scenarios-fair/run.log.',
  steps:[
   {title:'Sinh khóa theo 16 cụm',desc:'Tạo các khóa nằm sát nhau quanh 16 tâm cụm cộng nhiễu σ để thử thách tính phi tuyến.'},
   {title:'Nạp tuần tự theo lô 16',desc:'Đưa từng lô 16 cặp (key_cụm, value) vào bộ nhớ theo số lần nhắc đã cấu hình.'},
   {title:'Truy vấn phân biệt khóa',desc:'Đưa từng khóa cụ thể vào đọc lại value mà không bị trộn với các khóa hàng xóm.'},
   {title:'Chấm & so theo seed',desc:'So sánh độ chính xác truy xuất giữa Titans và TTT trên 3 seed.'},
  ],
  verdict:'Titans MLP vượt TTT-MLP ở 3/4 ô (+6 đến +14 điểm %) nhờ khả năng tách phi tuyến và luật cập nhật có momentum, dù độ chính xác tuyệt đối của mọi bộ nhớ đều ≤ 40% do nhiễu cụm rất mạnh.',
 },
};
const cellName=(r:Any)=>r.u!=null?`${r.n} × ${r.u}`:r.sigma!=null?`${r.n} · σ=${String(r.sigma).replace('.',',')} · ×${r.r}`:`${r.n} × ${r.r}`;
const sameCell=(a:Any,b:Any)=>['n','r','u','sigma'].every(k=>a[k]===b[k]);

function Scenarios({s,dark}:{s:Any;dark:boolean}){
 const models=Object.keys(s.models);
 const scens=['repeat','overwrite','cluster'].filter(x=>s.results.some((r:Any)=>r.scenario===x));
 const grid=dark?'#293538':'#dce5de',axis=dark?'#79898a':'#687a72';
 return <>
  <div className="section-heading"><h2>3. Ba kịch bản Titans có lợi thế (Nhắc lại · Ghi đè · Cụm)</h2><span>scenarios-fair/run.log</span></div>
  {scens.map(sc=>{
   const rows=s.results.filter((r:Any)=>r.scenario===sc);
   const cells=rows.filter((r:Any)=>r.model===models[0]);
   const ms=models.filter(m=>rows.some((r:Any)=>r.model===m));
   const vs=s.verdicts.filter((v:Any)=>v.scenario===sc);
   const pairNames=[...new Set(vs.map((v:Any)=>v.titans+' − '+v.ttt))] as string[];
   const barData=cells.map((c:Any)=>Object.fromEntries([
    ['cell',cellName(c)],
    ...ms.map(m=>[m,rows.find((x:Any)=>x.model===m&&sameCell(x,c))?.acc??0]),
   ]));
   const meta=SCEN_META[sc];
   const detail:DetailSpec={
    arch:meta.arch,
    data:meta.data,
    steps:meta.steps,
    verdict:meta.verdict,
    extra:<>
     <div className="table-wrap" style={{marginBottom:8}}><table><thead><tr><th>Ô</th>{ms.map(m=><th key={m}>{m}</th>)}</tr></thead><tbody>{cells.map((c:Any)=><tr key={cellName(c)}><td>{cellName(c)}</td>{ms.map(m=>{const r=rows.find((x:Any)=>x.model===m&&sameCell(x,c));return <td key={m} title={r?`seed: ${r.per_seed.map((x:number)=>pct(x)).join(' · ')}${r.acc_no_decay!=null?` · tắt quên: ${pct(r.acc_no_decay)}`:''}`:''}>{pct(r?.acc)}{r?.stale!=null&&<small> · cũ {pct(r.stale)}</small>}</td>})}</tr>)}</tbody></table></div>
     <div className="table-wrap"><table><thead><tr><th>Titans − TTT (đ%)</th>{cells.map((c:Any)=><th key={cellName(c)}>{cellName(c)}</th>)}</tr></thead><tbody>{pairNames.map(pn=><tr key={pn}><td>{pn}</td>{cells.map((c:Any)=>{const v=vs.find((x:Any)=>x.titans+' − '+x.ttt===pn&&sameCell(x.params,c));return <td key={cellName(c)} style={{color:v?.verdict>0?'var(--correct)':v?.verdict<0?'var(--incorrect)':undefined}}>{v?`${v.diff>=0?'+':''}${(v.diff*100).toFixed(0)}`:'—'}</td>})}</tr>)}</tbody></table></div>
    </>,
   };
   return <div className="panel chart-panel table-panel" key={sc}>
    <div className="panel-title"><div><h2>{meta?.title||sc}</h2><small>{meta?.sub||''}</small></div></div>
    <div className="chart-area">
     <ResponsiveContainer width="100%" height="100%">
      <BarChart data={barData} margin={{top:8,right:12,left:-8,bottom:4}}>
       <CartesianGrid stroke={grid} vertical={false}/>
       <XAxis dataKey="cell" stroke={axis} fontSize={10}/>
       <YAxis domain={[0,1]} stroke={axis} tickFormatter={(v)=>`${Math.round(v*100)}%`} fontSize={10}/>
       <Tooltip shared={false} cursor={{fill:'transparent'}} formatter={(v:Any,name:Any)=>[pct(Number(v)),String(name)]} contentStyle={{background:dark?'#172123':'#fff',border:`1px solid ${dark?'#344447':'#d6e0d8'}`,fontSize:11}}/>
       <Legend wrapperStyle={{fontSize:10}}/>
       {ms.map(m=><Bar key={m} dataKey={m} name={m} fill={SCEN_MODEL_COLOR[m]||'var(--muted)'} radius={[3,3,0,0]} isAnimationActive={false}/>)}
      </BarChart>
     </ResponsiveContainer>
    </div>
    <ChartDetails detail={detail}/>
   </div>;
  })}
 </>;
}

export default function Evidence({data,dark}:{data:Any;dark:boolean}){
 return <>
  <div className="page-head">
   <div>
    <div className="eyebrow">SO SÁNH THỰC NGHIỆM · TITANS VS TTT</div>
    <h1>Kết quả Titans sau khi sửa lỗi &amp; so sánh công bằng với TTT</h1>
    <p>Bấm nút <b>Chi tiết cấu trúc, dữ liệu &amp; quy trình test</b> ngay bên dưới từng biểu đồ để mở sơ đồ tuần tự 4 bước và bảng số liệu tương ứng.</p>
   </div>
   <span className="source-pill">NHÁNH MAIN · LOG ĐÃ SỬA</span>
  </div>

  {data?.mechanism_a2?<A2 m={data.mechanism_a2} dark={dark}/>:<div className="panel"><p className="note">Chưa có <code>docs/sniah_a2_results.json</code>.</p></div>}
  {data?.capacity?<Capacity c={data.capacity} dark={dark}/>:<div className="panel"><p className="note">Chưa có <code>docs/capacity_fair.json</code>.</p></div>}
  {data?.scenarios?<Scenarios s={data.scenarios} dark={dark}/>:<div className="panel"><p className="note">Chưa có <code>docs/scenarios_fair.json</code>.</p></div>}
 </>;
}
