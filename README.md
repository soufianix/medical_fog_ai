# Medical Fog AI: Random Forest risk classifier for Raspberry Pi Fog nodes

Real-time vital-sign risk classification (**Low / Medium / High**) running locally on Raspberry Pi
Fog nodes, fed by ESP32 devices over MQTT.

```
ESP32 --MQTT--> Raspberry Pi (Fog node: validate -> Random Forest) --MQTT--> local consumers
                                                        \--(optional, queued if offline)--> Cloud / dashboard
```

> **Research prototype. Not medically validated. Not for clinical use.**
> Read section 2 ("What the labels are") before quoting any accuracy figure.

---------------------------------------------------------------------------------------------------

## 1. Why Random Forest and not LSTM

The supplied dataset (`remote_health_monitoring_dataset-selected-columns.csv`, 6,500 rows) was inspected first:

| Finding | Value |
|---|---|
| Rows / columns | 6,500 / 10 |
| Missing values / duplicates | 0 / 0 |
| Rows per Patient_ID | exactly 1 (6,500 unique IDs) |
| Timestamp / time column | none |
| Target (label) column | **none** |
| Max absolute correlation between any two numeric columns | 0.033 (columns look independently generated) |
| Heart rate vs 60000 / RR-interval | r = 0.013 (should be ~1 physiologically) |
| Rows with systolic <= diastolic BP | 292 (impossible, removed) |

One snapshot per patient with no time axis means there are **no sequences**, so an LSTM has nothing to learn
from and sequences would have to be invented. A tabular model is the right fit. The second file
(`wearable_sports_health_dataset.csv`) was also analysed: its `Activity_Status` label scored chance level
(0.25 with 4 balanced classes, 5-fold Random Forest CV) and showed no temporal autocorrelation, so it was not used.

Random Forest: works on independent rows, runs in milliseconds on a Pi, needs no TensorFlow, is explainable
(feature importances), and one valid reading gives one prediction immediately (no window to fill).

## 2. What the labels are  (IMPORTANT)

The dataset has **no target column**. Labels are *computed* from the vitals with a simplified
**NEWS2 (scale 1)** scoring rule, implemented in `training/labeling.py`:

* Parameters used: respiratory rate, SpO2, systolic BP, heart rate, temperature.
* Not available in the data, assumed score 0: level of consciousness, supplemental oxygen.
* **High** = total score >= 7; **Medium** = total 5-6 *or* any single parameter scoring 3; **Low** = otherwise.

Consequences you must state in any report:
* The labels are **rule-derived, not clinician-annotated**; the data is **synthetic**.
* The model learns to *reproduce this rule*. Accuracy shows that the ML pipeline works; it is **not** a measure of
  clinical performance. A plain `if/else` implementation of the rule would be exact and even lighter; the Random
  Forest is used here because the project calls for a learned model on the Fog node.
* If your supervisor has other alert thresholds, edit `labeling.py` and retrain (section 5).

## 3. Project structure

```
medical_fog_ai/
├── dataset/
│   ├── remote_health_monitoring_dataset-selected-columns.csv
│   └── processed/{train,val,test}.csv      (created by training)
├── training/
│   ├── labeling.py          rule-derived labels (simplified NEWS2)
│   ├── preprocessing.py     cleaning, feature building, stratified split
│   ├── eda.py               dataset analysis + plots
│   ├── train.py             search, selection, learning curve, saves model + config
│   └── evaluate.py          test-set metrics, confusion matrix, importances
├── models/
│   ├── rf_model.joblib              deployed model
│   ├── baseline_decision_tree.joblib comparison only
│   └── config.json                  feature order, encoders, ranges, class names, versions
├── raspberry_pi/
│   ├── main.py              FogNode logic + CLI entry point
│   ├── mqtt_client.py       paho-mqtt wrapper (auto-reconnect, last-will)
│   ├── preprocessing.py     validation + feature vector (reads models/config.json)
│   ├── inference.py         model loading + prediction
│   ├── patient_manager.py   isolated per-patient state
│   ├── cloud_forwarder.py   optional cloud publishing with offline queue
│   ├── node_config.json     broker, topics, node->patients map, patient profiles, cloud
│   └── deploy/              systemd unit + Mosquitto config
├── tests/
│   ├── test_pipeline.py     34 automated checks
│   ├── simulate_esp32.py    simulated ESP32 publishers (test data only)
│   ├── mqtt_latency.py      end-to-end MQTT latency probe
│   └── benchmark.py         model size / RAM / CPU / latency
├── reports/                 plots + metrics produced by the scripts
├── requirements.txt         training + tests
└── requirements-pi.txt      Raspberry Pi runtime
```

`config.json` replaces the `scaler.pkl` / `label_encoder.pkl` of the original LSTM plan: a Random Forest is
invariant to feature scaling, and the class mapping is three fixed names (0=Low, 1=Medium, 2=High).

## 4. Install

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # development machine
# on a Raspberry Pi (inference only):
pip install -r requirements-pi.txt
```

**Version compatibility:** the model is a scikit-learn pickle. Use the *same* scikit-learn version for training and
on the Pi (pinned in both requirements files). If that version is not installable on your Pi OS, change the pin in
both files to a version available on both machines and re-run training. The node logs a warning on mismatch.

## 5. Run each stage

```bash
python -m training.eda          # dataset analysis  -> reports/eda/, reports/eda_summary.json
python -m training.train        # train + select    -> models/, dataset/processed/, reports/
python -m training.evaluate     # test set metrics  -> reports/test_metrics.json, *.png
pytest -v                       # 34 checks (labels, Pi/training parity, validation, patient isolation, queue)
```
`python -m training.train --quick` runs a tiny search for a smoke test. The seed is fixed (42).

### Method
* Features (8, fixed order): Age, Gender (female=0, male=1), Heart_Rate_bpm, SpO2_percent, Body_Temperature_C,
  Respiration_Rate_bpm, Systolic_BP_mmHg, Diastolic_BP_mmHg. Dropped: Patient_ID (identifier) and
  ECG_RR_Interval_ms (contradicts heart rate in this data).
* Cleaning: 6,500 -> 6,208 rows (292 with systolic <= diastolic removed). Missing values would be dropped, never imputed.
* Class distribution after cleaning: Low 2,198 / Medium 2,864 / High 1,146 -> `class_weight="balanced"`.
* Split: stratified 70/15/15 (4,345 / 931 / 932). Hyper-parameters chosen on the **validation** set only;
  the test set is never used for selection (only by `evaluate.py` and the consistency tests). There is no fitted scaler/encoder, so nothing can leak from the test set.
* Search: n_estimators {50,100} x max_depth {6,10,None} x min_samples_leaf {1,3,5} x max_features {sqrt,0.75,all}.
  Selection rule: smallest forest within 0.005 macro-F1 of the best (keeps the Pi model light).
* Selected: 50 trees, max_depth 10, min_samples_leaf 3, max_features 0.75 (15,278 nodes, ~353 KB on disk).
* Overfitting control: depth limit, minimum leaf size, validation-based selection, out-of-bag score as a cross-check.

## 6. Results (from the run that produced the shipped model)

| | Accuracy | Macro-F1 |
|---|---|---|
| Train | 0.9885 | 0.9886 |
| Validation | 0.9474 | 0.9447 |
| Out-of-bag (train) | 0.9436 | - |
| **Test (held out)** | **0.9378** | **0.9356** |
| Decision-tree baseline, test | 0.9077 | 0.9037 |

Test, per class (rule-derived labels):

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Low | 0.9261 | 0.9879 | 0.9560 | 330 |
| Medium | 0.9673 | 0.8953 | 0.9300 | 430 |
| **High** | 0.8956 | **0.9477** | 0.9209 | 172 |

Confusion matrix (rows = true, columns = predicted; Low, Medium, High):
```
[[326   4   0]
 [ 26 385  19]
 [  0   9 163]]
```
**High-risk safety:** of 172 High cases, 163 were found, 9 were predicted Medium and **0 were predicted Low**.
Feature importance (SpO2 0.365, respiratory rate 0.268, temperature 0.124, systolic BP 0.117, heart rate 0.107;
age, gender and diastolic BP < 0.01) confirms the model uses the same five vitals as the rule.

Limitations
* Errors concentrate near score boundaries (e.g. 26 Medium predicted Low). The learning curve (`reports/learning_curve.png`)
  is still rising, so more data would help.
* Test accuracy measures agreement with a rule on synthetic data, not clinical accuracy.
* Training ranges are narrow (e.g. HR 50-129). Outside them a forest cannot extrapolate: the node still predicts but
  reports `out_of_training_range` listing the affected fields. Treat those predictions as unreliable.
* Age, gender and diastolic BP are in the feature set (as agreed) but carry almost no weight; they can be removed
  to simplify the ESP32 payload if you retrain.

## 7. Raspberry Pi deployment

### 7.1 Local broker (works without Internet)
```bash
sudo apt install mosquitto mosquitto-clients
sudo cp raspberry_pi/deploy/mosquitto_local.conf /etc/mosquitto/conf.d/medical.conf
sudo systemctl restart mosquitto
```
Use a password file for anything other than an isolated test LAN (see comments in the file).

### 7.2 Copy the project, install, configure
Copy `raspberry_pi/`, `models/`, `tests/` and `requirements-pi.txt` to each Pi, then:
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-pi.txt
nano raspberry_pi/node_config.json
```
In `node_config.json`: set `mqtt.host` (usually `localhost`), and the `patients` registry.
**`age` and `gender` are set to `null` on purpose**: they are not measured by the ESP32. Either enter real values
per patient or send `age` / `gender` in the MQTT message (message values win). While they are missing, readings are
rejected with a clear reason instead of guessing.

### 7.3 Run
```bash
python -m raspberry_pi.main --node 1     # Raspberry Pi 1 -> P1, P2
python -m raspberry_pi.main --node 2     # Raspberry Pi 2 -> P3, P4
# as a service (auto-start, auto-restart):
sudo cp raspberry_pi/deploy/medical-fog@.service /etc/systemd/system/   # adjust User/paths first
sudo systemctl daemon-reload && sudo systemctl enable --now medical-fog@1
```
Logs: `logs/fog_node<N>.log` (rotating) and `logs/predictions_node<N>.csv` (every prediction with `inference_ms` and `pipeline_ms`).

### 7.4 MQTT interface

| Direction | Topic | Content |
|---|---|---|
| ESP32 -> Pi | `medical/patients/<ID>/vitals` | JSON below |
| Pi -> consumers | `medical/patients/<ID>/prediction` | prediction JSON |
| Pi -> consumers | `medical/patients/<ID>/rejected` | `{patient_id, node_id, reason, received_at_ms, seq}` |
| Pi status | `medical/fog/node<N>/status` | `online` / `offline` (retained, last-will) |

ESP32 payload (numbers must be JSON numbers; `gender` is `"Male"` or `"Female"`):
```json
{"patient_id":"P1","seq":42,"sent_at_ms":1796990008000,
 "heart_rate":78,"spo2":97.0,"temperature":36.9,"resp_rate":16,
 "systolic_bp":122,"diastolic_bp":78,"age":50,"gender":"Male"}
```
`patient_id` is optional but, if present, must equal the topic's ID (otherwise the reading is rejected). `seq`, `sent_at_ms`
and `timestamp` are optional and echoed back for latency measurement.

Prediction payload (abridged):
```json
{"patient_id":"P1","node_id":"1","predicted_class":"Low","predicted_class_id":0,
 "probabilities":{"Low":1.0,"Medium":0.0,"High":0.0},"out_of_training_range":[],
 "inference_ms":3.9,"pipeline_ms":4.1,"received_at_ms":...,"published_at_ms":...,"seq":42}
```

### 7.5 Behaviour guarantees (verified by the test suite and by an end-to-end run against a real Mosquitto broker)
* **Complete, valid readings only.** Missing field, non-number (strings, booleans), NaN/inf, value outside physiological
  limits, systolic <= diastolic, unknown gender, invalid JSON: the reading is rejected, a `rejected` message is published, no prediction is made.
* **No mixing between patients.** Each node subscribes only to its own patients' topics; the patient ID is taken from the topic,
  state is stored per patient, and a payload `patient_id` that disagrees with the topic is rejected.
* **No window needed.** Random Forest uses one reading per prediction. The per-patient history (`history_size`) is only for monitoring.
* **Independent Fog nodes.** Each Pi runs its own broker + model and needs only the LAN. Cloud forwarding is optional
  (`cloud.enabled`); if the cloud is unreachable, predictions are appended to `logs/cloud_queue_node<N>.jsonl`
  (bounded by `max_queue`) and resent automatically on reconnect.
* **Robust MQTT.** The node starts even if the broker is not up yet, reconnects automatically, and re-subscribes.

## 8. Performance testing

```bash
python tests/benchmark.py --n 2000                          # on each Pi: size, load time, RAM, CPU, latency
python tests/simulate_esp32.py --patients P1 P2 --count 20  # simulated devices (invalid messages: --invalid-rate 0.2)
python tests/mqtt_latency.py --host <pi-ip> --patient P1 --n 200 [--qos 0]
```

Numbers measured **in the development sandbox** (x86-64, 1 vCPU, scikit-learn 1.9.1), *not* on a Raspberry Pi:

| Metric | Random Forest | Decision tree baseline |
|---|---|---|
| Model file | 352.7 KB | 8.5 KB |
| Load time | 105 ms | 0.8 ms |
| RAM increase after load | ~19.6 MB (includes first-use library overhead) | ~0 |
| Single-row `predict_proba`, median / p95 | 2.36 / 3.19 ms | 0.065 / 0.097 ms |
| CPU time per prediction | 2.44 ms | 0.07 ms |
| Validate + predict, median / p95 | 2.35 / 3.27 ms | - |

Expect several times slower on a Raspberry Pi: **run `tests/benchmark.py` on your Pis and report those numbers.**

MQTT round trip through a fog node on one machine (sandbox, local Mosquitto, 100-200 messages, none lost):

| QoS (probe / node) | End-to-end mean | Node pipeline |
|---|---|---|
| 0 / 0 | 4.4 ms | 3.5 ms |
| 1 / 1 (default) | 43.9 ms | 4.5 ms |

QoS 1 added a nearly constant 20-40 ms here, independent of the model (consistent with TCP delayed-ACK interacting with the
broker's QoS-1 acknowledgements; this was observed, not proven). It is a reliability/latency trade-off: keep QoS 1 for
guaranteed delivery, or set `mqtt.qos` to 0 in `node_config.json` for lowest latency on a stable LAN.
Latencies across different machines need NTP-synchronised clocks.

**Comparing Fog vs Cloud-only**
1. Fog: run `mqtt_latency.py --host <pi-ip>` against the Pi's broker (device -> Pi -> device).
2. Cloud-only: deploy the same model behind a cloud broker/service that receives the same JSON and returns the same prediction message, and run the same probe with `--host <cloud-host>` from the same location.
3. Compare mean/p95/p99 end-to-end latency and message loss; then repeat 1 and 2 while disconnecting the Internet (Fog keeps answering, Cloud-only cannot), and compare bandwidth (bytes sent upstream: predictions only vs raw vitals).

## 9. Real vs simulated ESP32 devices
The model needs **all five vitals** (heart rate, SpO2, temperature, respiratory rate, systolic and diastolic BP). If your
real ESP32 sensor board does not measure some of them (typical pulse-oximeter + temperature boards do not measure
respiratory rate or blood pressure), those readings will be rejected: do not fill them with made-up numbers. Either add a
measurement source, or retrain with a labeling rule and feature set limited to what is actually measured.
`tests/simulate_esp32.py` generates random values for pipeline testing only (messages carry `"simulated": true`).
