import {useState} from 'react';
import {BookOpen,Layers,Shield} from 'lucide-react';
import {Bar,BarChart,CartesianGrid,Legend,Line,LineChart,ResponsiveContainer,Tooltip,XAxis,YAxis} from 'recharts';

type Any=any;

// Toàn bộ số liệu trong file này được trích nguyên văn từ paper:
// "Titans: Learning to Memorize at Test Time" (Behrouz, Zhong, Mirrokni — NeurIPS 2025, 5479_Titans_Learning_to_Memori.pdf).

type LmRow={model:string;hybrid?:boolean;titans?:boolean;wiki:number;lmbPpl:number;lmbAcc:number;piqa:number;hella:number;wino:number;arce:number;arcc:number;siqa:number;boolq:number;avg:number};
const LM_SCALES:Record<string,{label:string;rows:LmRow[]}>={
 '340M':{
  label:'340M params / 15B tokens (Bảng 6)',
  rows:[
   {model:'Transformer++',wiki:31.52,lmbPpl:41.08,lmbAcc:30.76,piqa:62.98,hella:34.76,wino:50.53,arce:45.21,arcc:24.05,siqa:36.81,boolq:58.24,avg:42.92},
   {model:'RetNet',wiki:32.50,lmbPpl:49.73,lmbAcc:28.24,piqa:62.61,hella:34.15,wino:50.91,arce:44.27,arcc:23.62,siqa:36.79,boolq:59.72,avg:42.54},
   {model:'GLA',wiki:28.51,lmbPpl:43.02,lmbAcc:28.73,piqa:64.05,hella:35.96,wino:50.00,arce:54.19,arcc:24.29,siqa:37.13,boolq:58.39,avg:44.09},
   {model:'Mamba',wiki:30.83,lmbPpl:40.21,lmbAcc:29.94,piqa:63.79,hella:35.88,wino:49.82,arce:49.24,arcc:24.56,siqa:35.41,boolq:60.07,avg:43.59},
   {model:'DeltaNet',wiki:28.65,lmbPpl:47.30,lmbAcc:28.43,piqa:63.52,hella:35.95,wino:49.63,arce:52.68,arcc:25.37,siqa:37.96,boolq:58.79,avg:44.04},
   {model:'TTT',wiki:27.44,lmbPpl:34.19,lmbAcc:30.06,piqa:63.97,hella:35.71,wino:50.08,arce:53.01,arcc:26.11,siqa:37.32,boolq:59.83,avg:44.51},
   {model:'Gated DeltaNet',wiki:27.01,lmbPpl:30.94,lmbAcc:34.11,piqa:63.08,hella:38.12,wino:51.60,arce:55.28,arcc:26.77,siqa:34.89,boolq:59.54,avg:45.42},
   {model:'Titans (LMM)',titans:true,wiki:26.18,lmbPpl:29.97,lmbAcc:34.98,piqa:64.73,hella:39.61,wino:51.85,arce:55.60,arcc:28.14,siqa:34.52,boolq:59.99,avg:46.17},
   {model:'Titans (MAC)*',hybrid:true,titans:true,wiki:25.43,lmbPpl:28.13,lmbAcc:36.00,piqa:65.32,hella:40.35,wino:51.21,arce:58.17,arcc:29.00,siqa:38.63,boolq:60.18,avg:47.36},
   {model:'Titans (MAG)*',hybrid:true,titans:true,wiki:25.07,lmbPpl:28.72,lmbAcc:36.71,piqa:64.88,hella:40.56,wino:52.49,arce:57.72,arcc:28.16,siqa:39.75,boolq:60.01,avg:47.54},
   {model:'Titans (MAL)*',hybrid:true,titans:true,wiki:24.69,lmbPpl:28.80,lmbAcc:35.74,piqa:64.97,hella:39.44,wino:51.97,arce:56.58,arcc:28.21,siqa:38.14,boolq:57.32,avg:46.55},
  ],
 },
 '400M':{
  label:'400M params / 15B tokens (Bảng 6)',
  rows:[
   {model:'Transformer++',wiki:30.63,lmbPpl:37.37,lmbAcc:29.64,piqa:64.27,hella:37.72,wino:51.53,arce:54.95,arcc:27.36,siqa:38.07,boolq:61.59,avg:45.64},
   {model:'RetNet',wiki:29.92,lmbPpl:46.83,lmbAcc:29.16,piqa:65.23,hella:36.97,wino:51.85,arce:56.01,arcc:27.55,siqa:37.30,boolq:59.66,avg:45.47},
   {model:'HGRN2',wiki:32.33,lmbPpl:47.14,lmbAcc:26.12,piqa:64.52,hella:35.45,wino:52.24,arce:55.97,arcc:25.51,siqa:37.35,boolq:59.02,avg:44.52},
   {model:'GLA',wiki:27.96,lmbPpl:36.66,lmbAcc:27.86,piqa:65.94,hella:37.41,wino:49.56,arce:56.01,arcc:26.36,siqa:38.94,boolq:59.84,avg:45.24},
   {model:'Mamba',wiki:29.22,lmbPpl:39.88,lmbAcc:29.82,piqa:65.72,hella:37.93,wino:50.11,arce:58.37,arcc:26.70,siqa:37.76,boolq:61.13,avg:45.94},
   {model:'Mamba2',wiki:26.34,lmbPpl:33.19,lmbAcc:32.03,piqa:65.77,hella:39.73,wino:52.48,arce:59.00,arcc:27.64,siqa:37.92,boolq:60.72,avg:46.91},
   {model:'DeltaNet',wiki:27.69,lmbPpl:44.04,lmbAcc:29.96,piqa:64.52,hella:37.03,wino:50.82,arce:56.77,arcc:27.13,siqa:38.22,boolq:60.09,avg:45.57},
   {model:'TTT',wiki:26.11,lmbPpl:31.52,lmbAcc:33.25,piqa:65.70,hella:39.11,wino:51.68,arce:58.04,arcc:28.99,siqa:38.26,boolq:59.87,avg:46.86},
   {model:'Gated DeltaNet',wiki:25.47,lmbPpl:29.24,lmbAcc:34.40,piqa:65.94,hella:40.46,wino:51.46,arce:59.80,arcc:28.58,siqa:37.43,boolq:60.03,avg:47.26},
   {model:'Samba*',hybrid:true,wiki:25.32,lmbPpl:29.47,lmbAcc:36.86,piqa:66.09,hella:39.24,wino:51.45,arce:60.12,arcc:27.20,siqa:38.68,boolq:58.22,avg:47.23},
   {model:'Gated DeltaNet-H2*',hybrid:true,wiki:24.19,lmbPpl:28.09,lmbAcc:36.77,piqa:66.43,hella:40.79,wino:52.17,arce:59.55,arcc:29.09,siqa:39.04,boolq:58.56,avg:47.69},
   {model:'Titans (LMM)',titans:true,wiki:25.03,lmbPpl:28.99,lmbAcc:35.21,piqa:65.85,hella:40.91,wino:52.19,arce:59.97,arcc:29.20,siqa:38.74,boolq:60.85,avg:47.83},
   {model:'Titans (MAC)*',hybrid:true,titans:true,wiki:25.61,lmbPpl:27.73,lmbAcc:36.92,piqa:66.39,hella:41.18,wino:52.80,arce:60.24,arcc:29.69,siqa:40.07,boolq:61.93,avg:48.65},
   {model:'Titans (MAG)*',hybrid:true,titans:true,wiki:23.59,lmbPpl:27.81,lmbAcc:37.24,piqa:66.80,hella:40.92,wino:53.21,arce:60.01,arcc:29.45,siqa:39.91,boolq:61.28,avg:48.60},
   {model:'Titans (MAL)*',hybrid:true,titans:true,wiki:23.93,lmbPpl:27.89,lmbAcc:36.84,piqa:66.29,hella:40.74,wino:52.26,arce:59.85,arcc:29.71,siqa:38.92,boolq:58.40,avg:47.87},
  ],
 },
 '760M':{
  label:'760M params / 30B tokens (Bảng 1 & 6)',
  rows:[
   {model:'Transformer++',wiki:25.21,lmbPpl:27.64,lmbAcc:35.78,piqa:66.92,hella:42.19,wino:51.95,arce:60.38,arcc:32.46,siqa:39.51,boolq:60.37,avg:48.69},
   {model:'RetNet',wiki:26.08,lmbPpl:24.45,lmbAcc:34.51,piqa:67.19,hella:41.63,wino:52.09,arce:63.17,arcc:32.78,siqa:38.36,boolq:57.92,avg:48.46},
   {model:'Mamba',wiki:28.12,lmbPpl:23.96,lmbAcc:32.80,piqa:66.04,hella:39.15,wino:52.38,arce:61.49,arcc:30.34,siqa:37.96,boolq:57.62,avg:47.22},
   {model:'Mamba2',wiki:22.94,lmbPpl:28.37,lmbAcc:33.54,piqa:67.90,hella:42.71,wino:49.77,arce:63.48,arcc:31.09,siqa:40.06,boolq:58.15,avg:48.34},
   {model:'DeltaNet',wiki:24.37,lmbPpl:24.60,lmbAcc:37.06,piqa:66.93,hella:41.98,wino:50.65,arce:64.87,arcc:31.39,siqa:39.88,boolq:59.02,avg:48.97},
   {model:'TTT',wiki:24.17,lmbPpl:23.51,lmbAcc:34.74,piqa:67.25,hella:43.92,wino:50.99,arce:64.53,arcc:33.81,siqa:40.16,boolq:59.58,avg:47.32},
   {model:'Gated DeltaNet',wiki:21.18,lmbPpl:22.09,lmbAcc:35.54,piqa:68.01,hella:44.95,wino:50.73,arce:66.87,arcc:33.09,siqa:39.21,boolq:59.14,avg:49.69},
   {model:'Samba*',hybrid:true,wiki:20.63,lmbPpl:22.71,lmbAcc:39.72,piqa:69.19,hella:47.35,wino:52.01,arce:66.92,arcc:33.20,siqa:38.98,boolq:61.24,avg:51.08},
   {model:'Gated DeltaNet-H2*',hybrid:true,wiki:19.88,lmbPpl:20.83,lmbAcc:39.18,piqa:68.95,hella:48.22,wino:52.57,arce:67.01,arcc:35.49,siqa:39.39,boolq:61.11,avg:51.49},
   {model:'Titans (LMM)',titans:true,wiki:20.04,lmbPpl:21.96,lmbAcc:37.40,piqa:69.28,hella:48.46,wino:52.27,arce:66.31,arcc:35.84,siqa:40.13,boolq:62.76,avg:51.56},
   {model:'Titans (MAC)*',hybrid:true,titans:true,wiki:19.93,lmbPpl:20.12,lmbAcc:39.62,piqa:70.46,hella:49.01,wino:53.18,arce:67.86,arcc:36.01,siqa:41.87,boolq:62.05,avg:52.51},
   {model:'Titans (MAG)*',hybrid:true,titans:true,wiki:18.61,lmbPpl:19.86,lmbAcc:40.98,piqa:70.25,hella:48.94,wino:52.89,arce:68.23,arcc:36.19,siqa:40.38,boolq:62.11,avg:52.50},
   {model:'Titans (MAL)*',hybrid:true,titans:true,wiki:19.07,lmbPpl:20.33,lmbAcc:40.05,piqa:69.99,hella:48.85,wino:53.02,arce:67.61,arcc:35.65,siqa:40.57,boolq:61.72,avg:52.29},
  ],
 },
 '1.3B':{
  label:'1.3B params / 100B tokens (Bảng 1 & 6)',
  rows:[
   {model:'Transformer++',wiki:18.53,lmbPpl:18.32,lmbAcc:42.60,piqa:70.02,hella:50.23,wino:53.51,arce:68.83,arcc:35.10,siqa:40.66,boolq:57.09,avg:52.25},
   {model:'RetNet',wiki:19.08,lmbPpl:17.27,lmbAcc:40.52,piqa:70.07,hella:49.16,wino:54.14,arce:67.34,arcc:33.78,siqa:40.78,boolq:60.39,avg:52.02},
   {model:'Mamba2',wiki:16.56,lmbPpl:12.56,lmbAcc:45.66,piqa:71.87,hella:55.67,wino:55.24,arce:72.47,arcc:37.88,siqa:40.20,boolq:60.13,avg:54.89},
   {model:'DeltaNet',wiki:17.71,lmbPpl:16.88,lmbAcc:42.46,piqa:70.72,hella:50.93,wino:53.35,arce:68.47,arcc:35.66,siqa:40.22,boolq:55.29,avg:52.14},
   {model:'Gated DeltaNet',wiki:16.42,lmbPpl:12.17,lmbAcc:46.65,piqa:72.25,hella:55.76,wino:57.45,arce:71.21,arcc:38.39,siqa:40.63,boolq:60.24,avg:55.32},
   {model:'Samba*',hybrid:true,wiki:16.13,lmbPpl:13.29,lmbAcc:44.94,piqa:70.94,hella:53.42,wino:55.56,arce:68.81,arcc:36.17,siqa:39.96,boolq:62.11,avg:54.00},
   {model:'Gated DeltaNet-H2*',hybrid:true,wiki:15.91,lmbPpl:12.55,lmbAcc:48.76,piqa:72.19,hella:56.88,wino:57.77,arce:71.33,arcc:39.07,siqa:41.91,boolq:61.55,avg:56.18},
   {model:'Titans (LMM)',titans:true,wiki:15.60,lmbPpl:11.41,lmbAcc:49.14,piqa:73.09,hella:56.31,wino:59.81,arce:72.43,arcc:40.82,siqa:42.05,boolq:60.97,avg:56.82},
   {model:'Titans (MAC)*',hybrid:true,titans:true,wiki:14.98,lmbPpl:11.19,lmbAcc:49.72,piqa:73.56,hella:57.10,wino:59.47,arce:72.95,arcc:41.96,siqa:42.12,boolq:60.74,avg:57.32},
   {model:'Titans (MAL)*',hybrid:true,titans:true,wiki:15.13,lmbPpl:11.28,lmbAcc:50.10,piqa:73.29,hella:56.74,wino:59.52,arce:73.09,arcc:41.37,siqa:41.88,boolq:61.09,avg:57.14},
  ],
 },
};

// Table 2: S-NIAH task from RULER benchmark
type SniahRow={model:string;hybrid?:boolean;titans?:boolean;pk:[number,number,number,number];n:[number,number,number,number];w:[number,number,number]};
const SNIAH_ROWS:SniahRow[]=[
 {model:'TTT',pk:[98.4,98.8,98.0,88.4],n:[60.2,36.6,10.2,4.4],w:[78.8,28.0,4.4]},
 {model:'Mamba2',pk:[98.6,61.4,31.0,5.4],n:[98.4,55.8,14.2,0.0],w:[42.2,4.2,0.0]},
 {model:'DeltaNet',pk:[96.8,98.8,98.6,71.4],n:[47.2,15.4,12.8,5.4],w:[46.2,20.0,1.6]},
 {model:'Titans (LMM)',titans:true,pk:[99.8,98.4,98.2,96.2],n:[100.0,99.8,93.4,80.2],w:[90.4,89.4,85.8]},
 {model:'Samba',hybrid:true,pk:[98.8,98.0,97.4,97.2],n:[98.8,98.6,96.2,95.6],w:[96.8,90.0,84.0]},
 {model:'Gated DeltaNet-H2*',hybrid:true,pk:[99.2,97.8,97.4,98.4],n:[98.0,97.8,96.2,95.8],w:[97.4,96.8,88.4]},
 {model:'Titans (MAC)',hybrid:true,titans:true,pk:[99.2,98.8,99.0,98.4],n:[99.6,98.2,97.6,97.4],w:[98.2,98.2,95.6]},
 {model:'Titans (MAG)',hybrid:true,titans:true,pk:[99.4,98.0,97.4,97.4],n:[99.2,98.8,97.2,98.6],w:[98.0,98.0,90.2]},
 {model:'Titans (MAL)',hybrid:true,titans:true,pk:[98.8,98.6,98.8,97.8],n:[99.8,98.1,96.8,96.4],w:[98.0,97.4,92.0]},
];

// Table 3: RULER benchmark (16K - 128K)
const RULER_ROWS=[
 {model:'Transformer',s16:81.4,s32:79.2,s64:63.4,s128:49.8,avg:68.5},
 {model:'Samba',s16:83.2,s32:80.8,s64:69.4,s128:34.6,avg:67.0},
 {model:'LongRoPE (Phi3-3.8B)',s16:90.8,s32:87.7,s64:79.8,s128:65.3,avg:80.9},
 {model:'EM-LLM',s16:89.4,s32:86.2,s64:80.4,s128:76.8,avg:83.2},
 {model:'Titans (MAC)',titans:true,s16:92.0,s32:89.2,s64:85.2,s128:80.4,avg:86.7},
];

// Table 4: Ablation Study
const ABLATION_ROWS=[
 {model:'LMM',lm:27.01,reason:47.83,longCtx:92.68,group:'Base'},
 {model:'+Attn (MAC)',lm:26.67,reason:48.65,longCtx:97.95,group:'Hybrid'},
 {model:'+Attn (MAG)',lm:25.70,reason:48.60,longCtx:96.70,group:'Hybrid'},
 {model:'+Attn (MAL)',lm:25.91,reason:47.87,longCtx:96.91,group:'Hybrid'},
 {model:'Linear Memory',lm:28.49,reason:46.97,longCtx:85.34,group:'Ablation'},
 {model:'w/o Convolution',lm:28.73,reason:45.82,longCtx:90.28,group:'Ablation'},
 {model:'w/o Momentum',lm:28.98,reason:45.49,longCtx:87.12,group:'Ablation'},
 {model:'w/o Weight Decay',lm:29.04,reason:45.11,longCtx:85.60,group:'Ablation'},
 {model:'w/o Persistent Memory',lm:27.63,reason:46.35,longCtx:92.49,group:'Ablation'},
];

// Table 9: In-context Recall
const RECALL_ROWS=[
 {model:'Transformers',swde:84.9,nq:23.0,drop:28.4,fda:72.5,squad:48.1,tqa:64.4},
 {model:'Gated DeltaNet',swde:63.2,nq:19.1,drop:26.7,fda:33.4,squad:39.6,tqa:59.7},
 {model:'Titans (LMM)',titans:true,swde:65.1,nq:20.7,drop:27.2,fda:37.3,squad:42.6,tqa:61.0},
];

// Table 10: MAD Synthetic Benchmark
const MAD_ROWS=[
 {model:'Transformers',comp:49.4,icr:100,fuzzy:48.2,copy:95.9,mem:83.8},
 {model:'Gated DeltaNet',comp:44.8,icr:100,fuzzy:32.5,copy:96.2,mem:81.7},
 {model:'Titans',titans:true,comp:49.6,icr:100,fuzzy:49.7,copy:99.4,mem:83.5},
];

// Table 7: Time Series Forecasting (MSE / MAE)
const TS_ROWS=[
 {ds:'ETTm1',nm:[0.358,0.387],simba:[0.383,0.396],itrans:[0.407,0.410],patch:[0.387,0.400],times:[0.400,0.406],dlin:[0.403,0.407]},
 {ds:'ETTm2',nm:[0.261,0.309],simba:[0.271,0.327],itrans:[0.288,0.332],patch:[0.281,0.326],times:[0.291,0.333],dlin:[0.350,0.401]},
 {ds:'ETTh1',nm:[0.420,0.421],simba:[0.441,0.432],itrans:[0.454,0.447],patch:[0.469,0.454],times:[0.458,0.450],dlin:[0.456,0.452]},
 {ds:'ETTh2',nm:[0.336,0.382],simba:[0.361,0.391],itrans:[0.383,0.407],patch:[0.387,0.407],times:[0.414,0.427],dlin:[0.559,0.515]},
 {ds:'ECL',nm:[0.162,0.261],simba:[0.169,0.274],itrans:[0.178,0.270],patch:[0.205,0.290],times:[0.192,0.295],dlin:[0.212,0.300]},
 {ds:'Traffic',nm:[0.415,0.289],simba:[0.493,0.291],itrans:[0.428,0.282],patch:[0.481,0.304],times:[0.620,0.336],dlin:[0.625,0.383]},
 {ds:'Weather',nm:[0.231,0.265],simba:[0.255,0.280],itrans:[0.258,0.278],patch:[0.259,0.281],times:[0.259,0.287],dlin:[0.265,0.317]},
];

// Table 8: DNA Modeling (GenomicsBenchmarks)
const DNA_ROWS=[
 {model:'CNN',cohn:69.5,ens:68.9,reg:93.3,prom:84.6,ocr:68.0},
 {model:'DNABERT',cohn:74.0,ens:85.7,reg:88.1,prom:85.6,ocr:75.1},
 {model:'GPT',cohn:70.5,ens:83.5,reg:91.5,prom:87.7,ocr:73.0},
 {model:'HyenaDNA',cohn:74.2,ens:89.2,reg:93.8,prom:96.6,ocr:80.9},
 {model:'Transformer++',cohn:73.4,ens:89.5,reg:89.9,prom:94.4,ocr:79.5},
 {model:'Mamba',cohn:73.0,ens:null,reg:null,prom:96.6,ocr:null},
 {model:'Based',cohn:74.6,ens:89.5,reg:89.5,prom:96.8,ocr:79.0},
 {model:'Neural Memory Module',titans:true,cohn:75.2,ens:89.6,reg:89.3,prom:96.6,ocr:79.9},
];

// BABILong (Appendix G.1, p.34)
const BABILONG_LENS=['2K','4K','8K','16K','32K','64K','128K','512K','1M','10M'];
const BABILONG_ARMT=[98,98,98,98,98,98,97,95,93,77];
const BABILONG_TITANS=[99,99,98,97,98,96,96,95,94,79];

const SNIAH_CHART_MODELS=[
 {key:'Titans (LMM)',color:'var(--chart-titans)',bold:true},
 {key:'TTT',color:'var(--chart-ttt)'},
 {key:'Mamba2',color:'var(--chart-window)'},
 {key:'DeltaNet',color:'#c9a227'},
 {key:'Titans (MAC)',color:'#3f9b6b',bold:true},
 {key:'Samba',color:'var(--chart-full)'},
 {key:'Gated DeltaNet-H2*',color:'#c98bb0'},
];

export default function PaperResults({dark}:{dark:boolean}){
 const [tab,setTab]=useState<'sniah'|'lm'|'ablation'|'more'>('sniah');
 const [sniahTask,setSniahTask]=useState<'pk'|'n'|'w'>('n');
 const [lmScale,setLmScale]=useState<'340M'|'400M'|'760M'|'1.3B'>('760M');

 const grid=dark?'#293538':'#dce5de';
 const axis=dark?'#79898a':'#687a72';
 const tipStyle={background:dark?'#172123':'#fff',border:`1px solid ${dark?'#344447':'#d6e0d8'}`,fontSize:11};

 const sniahChartData=(()=>{
  const lens=sniahTask==='w'?['2K','4K','8K']:['2K','4K','8K','16K'];
  return lens.map((len,idx)=>{
   const row:Any={length:len};
   for(const m of SNIAH_ROWS)row[m.model]=m[sniahTask][idx];
   return row;
  });
 })();

 const rulerChartData=[
  {length:'16K',Transformer:81.4,Samba:83.2,LongRoPE:90.8,'EM-LLM':89.4,'Titans (MAC)':92.0},
  {length:'32K',Transformer:79.2,Samba:80.8,LongRoPE:87.7,'EM-LLM':86.2,'Titans (MAC)':89.2},
  {length:'64K',Transformer:63.4,Samba:69.4,LongRoPE:79.8,'EM-LLM':80.4,'Titans (MAC)':85.2},
  {length:'128K',Transformer:49.8,Samba:34.6,LongRoPE:65.3,'EM-LLM':76.8,'Titans (MAC)':80.4},
 ];

 const scaleData=LM_SCALES[lmScale];
 const lmBarData=scaleData.rows.map(r=>({name:r.model.replace('*',''),avg:r.avg,wiki:r.wiki,titans:!!r.titans}));

 return <>
  <div className="page-head">
   <div>
    <div className="eyebrow">NEURIPS 2025 · BEHROUZ, ZHONG, MIRROKNI (GOOGLE RESEARCH)</div>
    <h1>Kết quả Paper Titans</h1>
    <p>Số liệu thực nghiệm gốc từ <code>5479_Titans_Learning_to_Memori.pdf</code> — <i>Titans: Learning to Memorize at Test Time</i>.</p>
   </div>
   <div className="seg-tabs">
    <button className={tab==='sniah'?'active':''} onClick={()=>setTab('sniah')}>S-NIAH &amp; RULER</button>
    <button className={tab==='lm'?'active':''} onClick={()=>setTab('lm')}>Language &amp; Reasoning</button>
    <button className={tab==='ablation'?'active':''} onClick={()=>setTab('ablation')}>Ablation (Bảng 4)</button>
    <button className={tab==='more'?'active':''} onClick={()=>setTab('more')}>Tác vụ mở rộng</button>
   </div>
  </div>

  <div className="truth">
   <BookOpen size={19}/>
   <div>
    <b>Phân biệt cấu hình Paper gốc với Memory Lab local</b>
    <p>Paper huấn luyện end-to-end các mô hình 170M–1.3B tham số trên 15B–100B token (FineWeb-Edu) với 4 biến thể: <b>LMM</b> (chỉ Neural Memory), <b>MAC</b> (Memory as a Context), <b>MAG</b> (Memory as a Gate) và <b>MAL</b> (Memory as a Layer). Còn tab <i>Kiểm tra truy xuất</i> trong app này gắn adapter lên backbone <code>Qwen2.5-0.5B</code> đóng băng.</p>
   </div>
   <span className="truth-tag">PAPER GỐC</span>
  </div>

  {tab==='sniah'&&<>
   <div className="panel lab-chart">
    <div className="panel-title">
     <div>
      <h2>Bảng 2 · S-NIAH (RULER Benchmark, 2K–16K token)</h2>
      <small>Độ chính xác (%) tìm kim trong đống cỏ khô · Titans (LMM) vượt xa TTT, Mamba2, DeltaNet ở chuỗi dài</small>
     </div>
     <div className="seg-tabs" style={{marginLeft:'auto'}}>
      <button className={sniahTask==='pk'?'active':''} onClick={()=>setSniahTask('pk')}>S-NIAH-PK</button>
      <button className={sniahTask==='n'?'active':''} onClick={()=>setSniahTask('n')}>S-NIAH-N</button>
      <button className={sniahTask==='w'?'active':''} onClick={()=>setSniahTask('w')}>S-NIAH-W</button>
     </div>
    </div>
    <div className="chart-area">
     <ResponsiveContainer width="100%" height="100%">
      <LineChart data={sniahChartData} margin={{top:8,right:16,left:-8,bottom:4}}>
       <CartesianGrid stroke={grid} vertical={false}/>
       <XAxis dataKey="length" stroke={axis} fontSize={10}/>
       <YAxis domain={[0,100]} stroke={axis} tickFormatter={v=>`${v}%`} fontSize={10}/>
       <Tooltip formatter={(v:Any)=>`${Number(v).toFixed(1)}%`} contentStyle={tipStyle}/>
       <Legend wrapperStyle={{fontSize:10}}/>
       {SNIAH_CHART_MODELS.map(m=><Line key={m.key} dataKey={m.key} stroke={m.color} strokeWidth={m.bold?2.8:1.6} dot={{r:m.bold?3.5:2.2}} isAnimationActive={false}/>)}
      </LineChart>
     </ResponsiveContainer>
    </div>
    <p className="note"><b>Điểm nhấn:</b> Ở <b>S-NIAH-N (16K)</b>, mô hình thuần bộ nhớ <code>Titans (LMM)</code> đạt <b>80.2%</b> trong khi <code>TTT</code> tụt xuống <b>4.4%</b>, <code>DeltaNet</code> <b>5.4%</b>, <code>Mamba2</code> <b>0.0%</b> nhờ cơ chế quên (weight decay) và momentum. Với nhóm hybrid, <code>Titans (MAC)</code> dẫn đầu ở S-NIAH-W 8K (<b>95.6%</b>).</p>
    <div className="table-wrap">
     <table>
      <thead>
       <tr>
        <th>Model</th>
        <th>PK 2K</th><th>PK 4K</th><th>PK 8K</th><th>PK 16K</th>
        <th>N 2K</th><th>N 4K</th><th>N 8K</th><th>N 16K</th>
        <th>W 2K</th><th>W 4K</th><th>W 8K</th>
       </tr>
      </thead>
      <tbody>
       {SNIAH_ROWS.map(r=><tr key={r.model} style={r.titans?{background:'var(--gold-row)'}:undefined}>
        <td><b>{r.model}</b>{r.hybrid?' (hybrid)':''}</td>
        {r.pk.map((v,i)=><td key={`pk${i}`}>{v.toFixed(1)}</td>)}
        {r.n.map((v,i)=><td key={`n${i}`}>{v.toFixed(1)}</td>)}
        {r.w.map((v,i)=><td key={`w${i}`}>{v.toFixed(1)}</td>)}
       </tr>)}
      </tbody>
     </table>
    </div>
   </div>

   <div className="panel table-panel">
    <div className="panel-title">
     <div>
      <h2>Bảng 3 · RULER Benchmark (Ngữ cảnh dài 16K–128K)</h2>
      <small>So sánh Titans (MAC) với Transformer, Samba, LongRoPE (Phi3-3.8B) và EM-LLM</small>
     </div>
    </div>
    <div className="chart-area" style={{height:250}}>
     <ResponsiveContainer width="100%" height="100%">
      <LineChart data={rulerChartData} margin={{top:8,right:16,left:-8,bottom:4}}>
       <CartesianGrid stroke={grid} vertical={false}/>
       <XAxis dataKey="length" stroke={axis} fontSize={10}/>
       <YAxis domain={[30,100]} stroke={axis} tickFormatter={v=>`${v}%`} fontSize={10}/>
       <Tooltip formatter={(v:Any)=>`${Number(v).toFixed(1)}%`} contentStyle={tipStyle}/>
       <Legend wrapperStyle={{fontSize:10}}/>
       <Line dataKey="Titans (MAC)" stroke="var(--chart-titans)" strokeWidth={3} dot={{r:4}} isAnimationActive={false}/>
       <Line dataKey="EM-LLM" stroke="#3f9b6b" strokeWidth={2} isAnimationActive={false}/>
       <Line dataKey="LongRoPE" name="LongRoPE (Phi3-3.8B)" stroke="var(--chart-ttt)" strokeWidth={1.8} isAnimationActive={false}/>
       <Line dataKey="Transformer" stroke="var(--chart-window)" strokeWidth={1.8} isAnimationActive={false}/>
       <Line dataKey="Samba" stroke="var(--chart-full)" strokeWidth={1.8} isAnimationActive={false}/>
      </LineChart>
     </ResponsiveContainer>
    </div>
    <div className="table-wrap" style={{marginTop:12}}>
     <table>
      <thead><tr><th>Model</th><th>16K</th><th>32K</th><th>64K</th><th>128K</th><th>Avg. ↑</th></tr></thead>
      <tbody>
       {RULER_ROWS.map(r=><tr key={r.model} style={r.titans?{background:'var(--gold-row)'}:undefined}>
        <td><b>{r.model}</b></td><td>{r.s16.toFixed(1)}</td><td>{r.s32.toFixed(1)}</td><td>{r.s64.toFixed(1)}</td><td>{r.s128.toFixed(1)}</td><td><b>{r.avg.toFixed(1)}</b></td>
       </tr>)}
      </tbody>
     </table>
    </div>
   </div>
  </>}

  {tab==='lm'&&<>
   <div className="panel lab-chart">
    <div className="panel-title">
     <div>
      <h2>Bảng 1 &amp; 6 · Language Modeling &amp; Common-Sense Reasoning</h2>
      <small>{scaleData.label} · Trung bình độ chính xác (Avg. ↑) qua 8 benchmark suy luận + LAMBADA</small>
     </div>
     <div className="seg-tabs" style={{marginLeft:'auto'}}>
      {(['340M','400M','760M','1.3B'] as const).map(s=><button key={s} className={lmScale===s?'active':''} onClick={()=>setLmScale(s)}>{s}</button>)}
     </div>
    </div>
    <div className="chart-area" style={{height:250}}>
     <ResponsiveContainer width="100%" height="100%">
      <BarChart data={lmBarData} margin={{top:8,right:12,left:-8,bottom:22}}>
       <CartesianGrid stroke={grid} vertical={false}/>
       <XAxis dataKey="name" stroke={axis} fontSize={9} angle={-18} textAnchor="end" interval={0} height={46}/>
       <YAxis domain={['dataMin - 2','dataMax + 1']} stroke={axis} fontSize={10}/>
       <Tooltip formatter={(v:Any)=>`${Number(v).toFixed(2)}%`} contentStyle={tipStyle}/>
       <Bar dataKey="avg" name="Avg. Accuracy (%)" fill="var(--chart-titans)" radius={[3,3,0,0]} isAnimationActive={false}/>
      </BarChart>
     </ResponsiveContainer>
    </div>
    <div className="table-wrap" style={{marginTop:10}}>
     <table>
      <thead>
       <tr>
        <th>Model</th><th>Wiki. ppl↓</th><th>LMB. ppl↓</th><th>LMB. acc↑</th><th>PIQA↑</th><th>Hella.↑</th><th>Wino.↑</th><th>ARC-e↑</th><th>ARC-c↑</th><th>SIQA↑</th><th>BoolQ↑</th><th>Avg. ↑</th>
       </tr>
      </thead>
      <tbody>
       {scaleData.rows.map(r=><tr key={r.model} style={r.titans?{background:'var(--gold-row)'}:undefined}>
        <td><b>{r.model}</b></td>
        <td>{r.wiki.toFixed(2)}</td><td>{r.lmbPpl.toFixed(2)}</td><td>{r.lmbAcc.toFixed(2)}</td>
        <td>{r.piqa.toFixed(2)}</td><td>{r.hella.toFixed(2)}</td><td>{r.wino.toFixed(2)}</td>
        <td>{r.arce.toFixed(2)}</td><td>{r.arcc.toFixed(2)}</td><td>{r.siqa.toFixed(2)}</td>
        <td>{r.boolq.toFixed(2)}</td><td><b>{r.avg.toFixed(2)}</b></td>
       </tr>)}
      </tbody>
     </table>
    </div>
    <p className="note" style={{marginTop:10}}><b>Nhận xét từ Paper:</b> Ở cả 4 kích thước (340M, 400M, 760M, 1.3B), <code>Titans (LMM)</code> vượt toàn bộ nhóm non-hybrid (kể cả Transformer++, Mamba2, TTT, Gated DeltaNet). Trong nhóm hybrid (*), cả 3 biến thể <code>MAC</code>, <code>MAG</code>, <code>MAL</code> đều vượt <code>Samba*</code> và <code>Gated DeltaNet-H2*</code>.</p>
   </div>
  </>}

  {tab==='ablation'&&<>
   <div className="panel lab-chart">
    <div className="panel-title">
     <div>
      <h2>Bảng 4 · Ablation Study (Đóng góp của từng thành phần)</h2>
      <small>Mỗi thành phần đều cải thiện đồng thời Language Modeling (ppl ↓), Reasoning (acc ↑) và Long Context BABILong (acc ↑)</small>
     </div>
    </div>
    <div className="chart-area" style={{height:260}}>
     <ResponsiveContainer width="100%" height="100%">
      <BarChart data={ABLATION_ROWS} margin={{top:8,right:12,left:-8,bottom:20}}>
       <CartesianGrid stroke={grid} vertical={false}/>
       <XAxis dataKey="model" stroke={axis} fontSize={9} angle={-15} textAnchor="end" interval={0} height={46}/>
       <YAxis domain={[40,100]} stroke={axis} tickFormatter={v=>`${v}%`} fontSize={10}/>
       <Tooltip formatter={(v:Any)=>`${Number(v).toFixed(2)}%`} contentStyle={tipStyle}/>
       <Legend wrapperStyle={{fontSize:10}}/>
       <Bar dataKey="longCtx" name="Long Context (acc ↑)" fill="var(--chart-titans)" radius={[3,3,0,0]} isAnimationActive={false}/>
       <Bar dataKey="reason" name="Reasoning (acc ↑)" fill="var(--chart-full)" radius={[3,3,0,0]} isAnimationActive={false}/>
      </BarChart>
     </ResponsiveContainer>
    </div>
    <div className="table-wrap" style={{marginTop:10}}>
     <table>
      <thead><tr><th>Cấu hình</th><th>Nhóm</th><th>Language Modeling (ppl ↓)</th><th>Reasoning (acc ↑)</th><th>Long Context (acc ↑)</th></tr></thead>
      <tbody>
       {ABLATION_ROWS.map(r=><tr key={r.model} style={r.group!=='Ablation'?{background:'var(--gold-row)'}:undefined}>
        <td><b>{r.model}</b></td><td>{r.group}</td><td>{r.lm.toFixed(2)}</td><td>{r.reason.toFixed(2)}</td><td><b>{r.longCtx.toFixed(2)}</b></td>
       </tr>)}
      </tbody>
     </table>
    </div>
   </div>

   <div className="detail-box">
    <div className="detail-grid">
     <div className="detail-item"><b>Đóng góp lớn nhất: Weight Decay &amp; Momentum</b><p>Bỏ <code>Weight Decay</code> (cơ chế quên) làm Long Context tụt từ <b>92.68% → 85.60%</b> và ppl tăng lên <b>29.04</b>. Bỏ <code>Momentum</code> (past surprise) làm Long Context giảm còn <b>87.12%</b>.</p></div>
     <div className="detail-item"><b>Bộ nhớ sâu (Deep Memory) vs Tuyến tính</b><p>Thay MLP bằng <code>Linear Memory</code> làm Long Context giảm mạnh từ <b>92.68% → 85.34%</b>. Kiến trúc <b>MAC</b> đạt Long Context cao nhất (<b>97.95%</b>), còn <b>MAG</b> có perplexity thấp nhất (<b>25.70</b>).</p></div>
    </div>
   </div>
  </>}

  {tab==='more'&&<>
   <div className="lab-bottom">
    <div className="panel">
     <div className="panel-title"><div><h2>Bảng 9 · In-Context Recall</h2><small>So sánh với Transformers &amp; Gated DeltaNet</small></div></div>
     <div className="table-wrap">
      <table>
       <thead><tr><th>Model</th><th>SWDE</th><th>NQ</th><th>DROP</th><th>FDA</th><th>SQUAD</th><th>TQA</th></tr></thead>
       <tbody>
        {RECALL_ROWS.map(r=><tr key={r.model} style={r.titans?{background:'var(--gold-row)'}:undefined}>
         <td><b>{r.model}</b></td><td>{r.swde}</td><td>{r.nq}</td><td>{r.drop}</td><td>{r.fda}</td><td>{r.squad}</td><td>{r.tqa}</td>
        </tr>)}
       </tbody>
      </table>
     </div>
    </div>

    <div className="panel">
     <div className="panel-title"><div><h2>Bảng 10 · MAD Synthetic Benchmark</h2><small>Compression, Recall, Copying &amp; Memorization</small></div></div>
     <div className="table-wrap">
      <table>
       <thead><tr><th>Model</th><th>Comp.</th><th>(Noisy) ICR</th><th>Fuzzy ICR</th><th>Sel. Copy</th><th>Mem.</th></tr></thead>
       <tbody>
        {MAD_ROWS.map(r=><tr key={r.model} style={r.titans?{background:'var(--gold-row)'}:undefined}>
         <td><b>{r.model}</b></td><td>{r.comp}</td><td>{r.icr}</td><td>{r.fuzzy}</td><td>{r.copy}</td><td>{r.mem}</td>
        </tr>)}
       </tbody>
      </table>
     </div>
    </div>
   </div>

   <div className="panel table-panel">
    <div className="panel-title"><div><h2>Mục G.1 · BABILong Benchmark (2K → 10M token)</h2><small>Fine-tuning setup: tích hợp Neural Memory (GPT2 + MAC + MAL) vs ARMT</small></div></div>
    <div className="table-wrap">
     <table>
      <thead><tr><th>Model</th>{BABILONG_LENS.map(l=><th key={l}>{l}</th>)}</tr></thead>
      <tbody>
       <tr><td>ARMT</td>{BABILONG_ARMT.map((v,i)=><td key={i}>{v}</td>)}</tr>
       <tr style={{background:'var(--gold-row)'}}><td><b>GPT2 + MAC + MAL (Titans)</b></td>{BABILONG_TITANS.map((v,i)=><td key={i}><b>{v}</b></td>)}</tr>
      </tbody>
     </table>
    </div>
   </div>

   <div className="panel table-panel">
    <div className="panel-title"><div><h2>Bảng 7 · Dự báo chuỗi thời gian (Time Series Forecasting)</h2><small>MSE / MAE (càng thấp càng tốt) · Neural Memory thay thế Mamba trong khung Simba</small></div></div>
    <div className="table-wrap">
     <table>
      <thead><tr><th>Dataset</th><th>Neural Memory (MSE/MAE)</th><th>Simba</th><th>iTransformer</th><th>PatchTST</th><th>TimesNet</th><th>DLinear</th></tr></thead>
      <tbody>
       {TS_ROWS.map(r=><tr key={r.ds}>
        <td><b>{r.ds}</b></td>
        <td style={{background:'var(--gold-row)'}}><b>{r.nm[0].toFixed(3)} / {r.nm[1].toFixed(3)}</b></td>
        <td>{r.simba[0].toFixed(3)} / {r.simba[1].toFixed(3)}</td>
        <td>{r.itrans[0].toFixed(3)} / {r.itrans[1].toFixed(3)}</td>
        <td>{r.patch[0].toFixed(3)} / {r.patch[1].toFixed(3)}</td>
        <td>{r.times[0].toFixed(3)} / {r.times[1].toFixed(3)}</td>
        <td>{r.dlin[0].toFixed(3)} / {r.dlin[1].toFixed(3)}</td>
       </tr>)}
      </tbody>
     </table>
    </div>
   </div>

   <div className="panel table-panel">
    <div className="panel-title"><div><h2>Bảng 8 · DNA Modeling (GenomicsBenchmarks)</h2><small>Top-1 classification accuracy (%)</small></div></div>
    <div className="table-wrap">
     <table>
      <thead><tr><th>Model</th><th>Enhancer Cohn</th><th>Enhancer Ens</th><th>Human Reg.</th><th>Non-TATA Promoters</th><th>Human OCR Ens.</th></tr></thead>
      <tbody>
       {DNA_ROWS.map(r=><tr key={r.model} style={r.titans?{background:'var(--gold-row)'}:undefined}>
        <td><b>{r.model}</b></td>
        <td>{r.cohn.toFixed(1)}</td>
        <td>{r.ens!=null?r.ens.toFixed(1):'—'}</td>
        <td>{r.reg!=null?r.reg.toFixed(1):'—'}</td>
        <td>{r.prom.toFixed(1)}</td>
        <td>{r.ocr!=null?r.ocr.toFixed(1):'—'}</td>
       </tr>)}
      </tbody>
     </table>
    </div>
   </div>
  </>}

  <div className="result-note" style={{marginTop:16}}>
   <Shield size={15}/>
   <span><Layers size={13} style={{verticalAlign:'middle',marginRight:4}}/>Tất cả bảng số liệu (Bảng 1–4, 6–10 và Mục G.1) được trích trực tiếp từ tệp <code>5479_Titans_Learning_to_Memori.pdf</code> (NeurIPS 2025).</span>
  </div>
 </>;
}
