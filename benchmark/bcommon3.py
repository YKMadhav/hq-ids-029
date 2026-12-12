"""Four-source NetFlow-v3 samples (UNSW-NB15, ToN-IoT, BoT-IoT, CSE-CIC-IDS2018), 47 model features."""
import numpy as np, pandas as pd
DATA = '/home/claude/work/data_v3'
SRC = ['NF3_UNSW', 'NF3_TON', 'NF3_BOT', 'NF3_CIC18']
UNIFY = {
 'NF3_UNSW': {'Benign': 'Benign', 'DoS': 'DoS', 'Reconnaissance': 'Recon', 'Backdoor': 'Backdoor', 'Exploits': 'Exploits', 'Fuzzers': 'Fuzzers', 'Generic': 'Generic', 'Shellcode': 'Shellcode', 'Analysis': 'Analysis', 'Worms': 'Worms'},
 'NF3_TON': {'Benign': 'Benign', 'dos': 'DoS', 'ddos': 'DDoS', 'scanning': 'Recon', 'password': 'BruteForce', 'injection': 'Web', 'xss': 'Web', 'Backdoor': 'Backdoor', 'mitm': 'MITM', 'ransomware': 'Ransomware'},
 'NF3_BOT': {'Benign': 'Benign', 'DoS': 'DoS', 'DDoS': 'DDoS', 'Reconnaissance': 'Recon', 'Theft': 'Theft'},
 'NF3_CIC18': {'Benign': 'Benign', 'DoS_attacks-Hulk': 'DoS', 'DoS_attacks-GoldenEye': 'DoS', 'DoS_attacks-Slowloris': 'DoS', 'DoS_attacks-SlowHTTPTest': 'DoS', 'DDOS_attack-HOIC': 'DDoS', 'DDOS_attack-LOIC-UDP': 'DDoS',
               'DDoS_attacks-LOIC-HTTP': 'DDoS', 'SSH-Bruteforce': 'BruteForce', 'FTP-BruteForce': 'BruteForce', 'Brute_Force_-Web': 'Web', 'Brute_Force_-XSS': 'Web', 'SQL_Injection': 'Web', 'Bot': 'Botnet', 'Infilteration': 'Infiltration'}}
MULTI = ['DoS', 'DDoS', 'Recon', 'BruteForce', 'Web', 'Backdoor']
META = ['source', 'pool', 'FLOW_START_MILLISECONDS', 'FLOW_END_MILLISECONDS', 'IPV4_SRC_ADDR', 'L4_SRC_PORT', 'IPV4_DST_ADDR', 'L4_DST_PORT', 'Label', 'Attack', 'fam']
def load():
    out = {}
    for s in SRC:
        d = pd.read_csv(f'{DATA}/{s}.csv'); d['fam'] = d.Attack.map(UNIFY[s]); assert d.fam.notna().all(), (s, d[d.fam.isna()].Attack.unique()); out[s] = d
    return out
def feats(d): return [c for c in d.columns if c not in META]
def X_of(d, cols):
    v = d[cols].values.astype(float); v = np.where(np.isfinite(v), v, 0.0)   # v3 has NaN in *_SECOND_BYTES for ~5% of UNSW and 2.5% of BoT rows
    return np.log1p(np.abs(v))
