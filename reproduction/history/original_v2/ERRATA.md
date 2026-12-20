# Errata

These corrections concern text only. No computed output changes. The files themselves are left unchanged, because the reproduction manifest records their SHA-256 digests (code and outputs), and that manifest was reproduced on three machines and two operating systems. Editing them would break the recorded match.

1. **`validation/DIAGNOSIS.md`, V3 diagnosis.** The text says requests per consent fell "from ~26 to ~18 per day (−45 %)". A fall from 26 to 18 is about **−31 %**. The figures 26 and 18 are correct, and so is the paper and supplement, which state −31 %.

2. **`bursts.py`, module docstring.** It gives the CDR energy share of unattended API calls as "22 %". The value the code computes and uses is **26 %** (f = 0.2597, back-computed from `burst_closed_form.csv`: PAR = 935.78 at P = 3600 s, J = 1 s). The banking value, 55 %, is correct. The paper uses 26 % and 55 %.
