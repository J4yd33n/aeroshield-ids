# AeroShield v2: ADS-B intrusion detection (DNMM Lagos)

Run it:

```
pip install -r requirements.txt
python api.py            # http://127.0.0.1:5000
python evaluate.py       # benchmark + ablation (about 3 minutes)
```

`ids_engine.py`, `static/`, `templates/` and the old `alerts.json` flow are superseded; you can leave them or delete them.

## Architecture

```
adsb_sim.py   Simulated ADS-B traffic (icao, callsign, lat, lon, alt, speed, heading, ts)
              + 5 labelled attack scenarios. Ground truth stays inside the simulator.
detector.py   Layer 1 physics/protocol rules  +  Layer 2 Isolation Forest  ->  Layer 3 fusion
ml_model.py   Isolation Forest, trained once on clean traffic, never retrained live
engine.py     1 Hz loop: simulator -> detector -> SQLite store (runs inside the Flask process)
store.py      SQLite alert history (aeroshield.db)
api.py        /aircraft /alerts /alerts/stream /attack /metrics /incidents /report /health /reset
dashboard.html  Radar plotting real tracks, alert feed with reasons, replay, light/dark theme
evaluate.py   Scores alerts against ground truth; ablation: rules vs forest vs hybrid
```

The detector sees only decoded messages. `evaluate.py` and `/metrics` are the only places labels are read.

## Attacks and how they are caught

| Scenario | Signature the detector uses |
|---|---|
| GHOST_AIRCRAFT | track appears inside coverage at high altitude; reported heading disagrees with the path flown |
| POSITION_SPOOFING | impossible position jump, or heading/path disagreement (slow drift) |
| ICAO_DUPLICATION | same ICAO reported from two places, repeated jumps |
| REPLAY_ATTACK | position jumps backwards along the aircraft's own track |
| MESSAGE_FLOODING | message rate per ICAO far above normal |

Every alert carries a score, a severity and a plain-language reason.

## Benchmark (synthetic traffic, 5 seeds, 105 attacks)

Run `python evaluate.py` to reproduce; results are saved to `benchmark_results.json`.

| Mode | Attacks detected | Type correct | Alert precision | Median delay |
|---|---|---|---|---|
| Rules only | 105/105 | 105/105 | 1.00 | 0 s |
| Isolation Forest only | 1/105 | 0/1 | 0.33 | n/a |
| Hybrid (shipped) | 105/105 | 105/105 | 0.99 | 0 s |

Clean traffic: 0.67 false alerts per hour (1 in 1.5 simulated hours). Median processing time about 0.3 ms per message.

## Read this before you quote the numbers

- **The traffic and attacks are simulated.** I wrote the attack scenarios and the rules in the same project, so the 100% figures show the rules match my own scenarios. They say nothing about real airspace. Say so to the judges.
- **The Isolation Forest does not detect attacks on its own.** An Isolation Forest cannot flag a value far outside its training range, so on its own it missed almost everything. Its job here is a calibrated anomaly score that raises the fused score, plus a persistent-anomaly fallback. The rules do the detecting. This is an honest finding and worth presenting as one.
- **Stealthy attacks are not covered.** A drift slower than the 8 degree heading tolerance, or a replay with no position jump, would slip through.
- **Receiver model is simple.** No coverage holes, multipath or real decoding errors. Real aircraft that take off inside coverage are low altitude, which is why the "new track" rule only fires above 15,000 ft.
- **MITRE labels are indicative.** Verify the ATT&CK for ICS mapping (T0856, T0814, T1036) before citing it. Standards listed in the About box are alignment references, not a certification.

## Changes from v1 worth knowing

- The old engine retrained its forest on a sliding window that included attacks, so a sustained attack became "normal"; the new model is trained once on clean traffic.
- The old `anomaly_score()` in `ml_model.py` trained on random numbers on every call, so its score was noise. It is replaced by `BaselineModel`.
- `/` no longer exposes the whole project folder (v1 served `api.py`, logs and alert files).
- `/attack` now injects a real scenario into the simulated traffic instead of a fixed 0.78 score.
