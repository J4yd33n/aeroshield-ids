# AeroShield IDS

### An ADS-B Airspace Intrusion Detection and Monitoring Prototype

AeroShield IDS is a cybersecurity prototype designed to detect suspicious activity in simulated ADS-B air traffic. It monitors aircraft behaviour, identifies potential threats, and presents security incidents through a live airspace monitoring dashboard.

The project explores how cybersecurity monitoring techniques can help identify suspicious aircraft tracking behaviour and potential attacks against ADS-B surveillance systems.

**Live Demo:** https://aeroshield-ids.onrender.com

**GitHub:** https://github.com/J4yd33n/aeroshield-ids

---

## The Problem

Automatic Dependent Surveillance-Broadcast (ADS-B) allows aircraft to broadcast information such as their identity, position, altitude, and velocity.

However, ADS-B does not provide built-in authentication or encryption for its broadcast messages. This creates opportunities for malicious or manipulated transmissions to appear as legitimate aircraft information.

AeroShield IDS explores how suspicious ADS-B behaviour can be detected and investigated through an intrusion detection and monitoring system.

## Key Features

- **Aircraft Radar Dashboard:** Displays simulated aircraft movement around Murtala Muhammed International Airport (DNMM), Lagos.
- **Behaviour-Based Detection:** Uses explainable detection rules to identify suspicious aircraft behaviour and message patterns.
- **Threat Monitoring:** Detects five simulated attack categories:
  - Ghost Aircraft
  - Position Spoofing
  - ICAO Duplication
  - Replay Attack
  - Message Flooding
- **Live Security Alerts:** Displays detected threats and their severity.
- **Incident Correlation:** Groups related security alerts into incidents.
- **Evidence Tracking:** Provides incident details and supporting detection evidence.
- **Severity Escalation:** Updates incident severity when stronger evidence is detected.
- **Benchmarking:** Evaluates detection performance against simulator ground truth.

## How It Works

AeroShield IDS uses a simulated ADS-B traffic environment and a detection pipeline.

1. The simulator generates aircraft messages and movement.
2. The detection engine analyses aircraft behaviour and message patterns.
3. Suspicious activity triggers security alerts.
4. Related alerts are correlated into security incidents.
5. The dashboard displays aircraft activity, alerts, incident details, and evidence.

## Detection Approach

The deployed detection engine primarily uses explainable rule-based checks.

An Isolation Forest model is also included in the project for experimentation and comparative benchmarking. It is not the primary live detection method in the deployed prototype.

This approach prioritises interpretable detection decisions and makes it easier to investigate why an alert was generated.

## Technology Stack

| Component | Technology |
|---|---|
| Backend | Python, Flask |
| Detection | Python-based detection rules |
| Machine Learning | Scikit-learn, Isolation Forest |
| Data Storage | SQLite |
| Frontend | HTML, CSS, JavaScript |
| Radar Visualisation | Browser-based dashboard |
| Deployment | Render, Gunicorn |

## Benchmark Results

In the latest larger simulator benchmark, the rule-based detector produced the following results:

| Metric | Result |
|---|---:|
| Attack incidents detected | 105/105 |
| Incident-level recall | 100% |
| Notification-level precision | 61.8% |
| F1-score | 76.4% |
| Median detection delay | 0 seconds |
| Unmatched notifications outside attack windows | 0 |

The clean-traffic test produced one alert during 1.5 simulated hours.

These results are from controlled simulation and are not evidence of equivalent performance against real-world ADS-B traffic. Notification-level precision is lower than incident-level recall because the system can generate multiple notifications during an attack incident.

## Installation and Setup

### Requirements

- Python 3.10 or later
- Git

### 1. Clone the repository

```bash
git clone https://github.com/J4yd33n/aeroshield-ids.git
cd aeroshield-ids
```

### 2. Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Start AeroShield IDS

```bash
python api.py
```

Open the dashboard:

```text
http://127.0.0.1:5000
```

The Flask application starts the background simulation and detection engine automatically. You do not need to launch `ids_engine.py` in a separate terminal.

## Demonstration

To demonstrate the prototype:

1. Open the dashboard.
2. Observe simulated aircraft moving across the radar.
3. Watch the live security alert panel.
4. Observe a detected threat and its severity.
5. Open an incident to inspect its details and evidence.
6. Demonstrate incident correlation and severity escalation.

## Project Limitations

AeroShield IDS is a research and educational prototype.

- Aircraft traffic is simulated, not received from a live ADS-B receiver.
- The prototype is not connected to operational air traffic control infrastructure.
- Detection performance has been evaluated in controlled simulation, not validated against real-world attack campaigns.
- Alerts should not be treated as confirmed real-world security incidents.

The project is intended to demonstrate cybersecurity monitoring, anomaly detection, incident correlation, and security visualisation concepts.

## Author

Independently designed and developed as a cybersecurity hackathon project.

**AeroShield IDS — Exploring a more secure approach to airspace monitoring.**