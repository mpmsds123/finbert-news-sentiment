"""Rebuild the saved local Kaggle universe and evaluate FinBERT."""
from pathlib import Path
import numpy as np
import pandas as pd
import kagglehub
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm.auto import trange
import yfinance as yf

universe = "A AAPL ABBV ACGL ACN ADBE ADI ADM ADP ADSK AEE AES AFL AIG AIZ AJG AKAM ALB ALGN ALL ALLE AMAT AMD AME AMGN AMP AMT AMZN ANET AON AOS APH APO APP ARE ARES AVB AVGO AVY AWK AXP AZO BAC BAX BDX BEN BG BIIB BK BLDR BLK BMY BR BRO BSX BX BXP C CAG CAT CCI CCL CDNS CDW CF CFG CHD CHRW CHTR CI CINF CL CLX CMCSA CME CMG CMI CMS CNC CNP COF COO COP COR CPB CPRT CPT CRH CRL CRM CSCO CSGP CSX CTAS CTSH CVS D DAL DD DE DECK DG DGX DHI DHR DLR DLTR DOC DOV DOW DPZ DRI DTE DUK DVA DVN DXCM EA EBAY ED EFX EL EME EMR EOG EPAM EQIX EQT ERIE ESS ETN ETR EW EXPD EXPE EXR F FANG FAST FCX FDS FDX FE FICO FIS FISV FITB FIX FOX FOXA FSLR FTNT GD GILD GIS GNRC GOOG GOOGL GPC GPN GRMN GWW HAL HAS HBAN HCA HD HIG HLT HOLX HSIC HSY HUM IBKR IBM ICE IDXX IEX IFF INCY INTU IP IR IT ITW IVZ JBHT JBL JCI JNJ KEY KEYS KIM KKR KLAC KMB KMI KO KR L LDOS LEN LH LII LLY LMT LNT LOW LRCX LULU LUV LVS LYB LYV MA MAA MAR MAS MCD MCHP MCK MCO MDLZ MDT MET MKC MLM MMM MNST MO MOH MOS MPC MPWR MRK MS MSCI MSI MTB MTD MU NCLH NDAQ NDSN NEE NEM NFLX NI NOC NOW NRG NSC NTAP NTRS NVDA NVR NWS NWSA NXPI O OKE OMC ORCL ORLY OXY PANW PAYC PAYX PCG PEG PEP PFE PFG PG PGR PH PHM PKG PNC PNR PODD POOL PPG PPL PRU PSA PTC PWR Q QCOM RCL REG REGN RF RJF RL RMD ROK ROL ROP RSG SBAC SBUX SHW SJM SLB SNDK SNPS SO SPG SRE STE STLD STX STZ SWK SYK SYY TAP TDY TECH TEL TGT TJX TMO TMUS TPL TRGP TRMB TROW TRV TSCO TSLA TSN TXN TXT TYL UAL UDR UHS ULTA UNH UNP UPS URI USB VLO VMC VRSK VRSN VRTX VTR VZ WAB WAT WDAY WDC WEC WFC WM WMB WRB WSM WST WTW WYNN XEL XOM XYL YUM ZBRA ZTS".split()
root = Path("finbert_rerun")
root.mkdir(exist_ok=True)
p = Path(kagglehub.dataset_download("miguelaenlle/massive-stock-news-analysis-db-for-nlpbacktests"))
news = pd.read_csv(next(p.rglob("analyst_ratings_processed.csv")), usecols=["stock","title","date"])
news = news[news.stock.isin(universe)].dropna().drop_duplicates().copy()
print("Rebuilt headline keys:", len(news), "stocks:", news.stock.nunique(), flush=True)
texts = sorted(news.title.unique(), key=len)
model_id = "ProsusAI/finbert"
tok = AutoTokenizer.from_pretrained(model_id)
net = AutoModelForSequenceClassification.from_pretrained(model_id).eval().to("cuda")
label = {v.lower():k for k,v in net.config.id2label.items()}
score = {}
with torch.inference_mode():
    for i in trange(0,len(texts),128):
        batch = texts[i:i+128]
        inputs = tok(batch,padding=True,truncation=True,max_length=128,return_tensors="pt").to("cuda")
        probs = net(**inputs).logits.float().softmax(-1)
        score.update(zip(batch,(probs[:,label["positive"]]-probs[:,label["negative"]]).tolist()))
news["sentiment"] = news.title.map(score)
news.to_parquet(root/"sentiment_final.parquet", index=False)
dates = pd.to_datetime(news.date,utc=True,format="mixed")
quotes = yf.download(universe,start=(dates.min()-pd.Timedelta(days=15)).date(),end=(dates.max()+pd.Timedelta(days=20)).date(),auto_adjust=True,progress=False)["Close"]
quotes = quotes.rename_axis(index="trading_date",columns="stock").stack().rename("close").reset_index()
quotes.to_parquet(root/"prices_raw.parquet",index=False)
