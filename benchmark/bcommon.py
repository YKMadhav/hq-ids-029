import json, numpy as np, pandas as pd
DATA = '/home/claude/work/data'
SRC = ['NF_UNSW', 'NF_TON', 'NF_CIC18']
UNIFY = {
 'NF_UNSW': {'Benign': 'Benign', 'DoS': 'DoS', 'Reconnaissance': 'Recon', 'Backdoor': 'Backdoor', 'Exploits': 'Exploits', 'Fuzzers': 'Fuzzers', 'Generic': 'Generic', 'Shellcode': 'Shellcode', 'Analysis': 'Analysis', 'Worms': 'Worms'},
 'NF_TON': {'Benign': 'Benign', 'dos': 'DoS', 'ddos': 'DDoS', 'scanning': 'Recon', 'password': 'BruteForce', 'injection': 'Web', 'xss': 'Web', 'backdoor': 'Backdoor', 'mitm': 'MITM', 'ransomware': 'Ransomware'},
 'NF_CIC18': {'Benign': 'Benign', 'DoS attacks-Hulk': 'DoS', 'DoS attacks-GoldenEye': 'DoS', 'DoS attacks-Slowloris': 'DoS', 'DoS attacks-SlowHTTPTest': 'DoS', 'DDOS attack-HOIC': 'DDoS', 'DDOS attack-LOIC-UDP': 'DDoS',
              'DDoS attacks-LOIC-HTTP': 'DDoS', 'SSH-Bruteforce': 'BruteForce', 'FTP-BruteForce': 'BruteForce', 'Brute Force -Web': 'Web', 'Brute Force -XSS': 'Web', 'SQL Injection': 'Web', 'Bot': 'Botnet', 'Infilteration': 'Infiltration'}}
MULTI = ['DoS', 'DDoS', 'Recon', 'BruteForce', 'Web', 'Backdoor']        # families present in >=2 of the three sources
def load():
    out = {}
    for s in SRC:
        d = pd.read_csv(f'{DATA}/{s}.csv'); d['fam'] = d.Attack.map(UNIFY[s]); assert d.fam.notna().all(), (s, d[d.fam.isna()].Attack.unique())
        out[s] = d
    return out
META = ['source', 'pool', 'IPV4_SRC_ADDR', 'L4_SRC_PORT', 'IPV4_DST_ADDR', 'L4_DST_PORT', 'Label', 'Attack', 'fam']
def feats(d): return [c for c in d.columns if c not in META]
def X_of(d, cols): return np.log1p(np.abs(d[cols].values.astype(float)))
