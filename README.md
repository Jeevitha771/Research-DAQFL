# DAQFL on Windows

This project reconstructs the experiment described by Qu et al. in *DAQFL: Dynamic Aggregation Quantum Federated Learning Algorithm for Intelligent Diagnosis in Internet of Medical Things*, IEEE Internet of Things Journal, 2025, pp. 39313–39324. It runs both public benchmarks in a single process that simulates the server and clients. [Paper DOI](https://doi.org/10.1109/JIOT.2025.3537614)

## Run in VS Code

Open this folder in VS Code and press **Ctrl+Shift+B** for the quick suite. To use the 200-round schedule, choose **Terminal → Run Task → DAQFL: Run Table I schedule**. The integrated task terminal prints test accuracy, macro-F1 and runtime as training progresses. VS Code requires workspace trust for tasks. The saved results can be inspected in Restricted Mode.

For an individual run, use the integrated PowerShell terminal.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run.ps1 --dataset wdbc --scenario iid --clients 2 --rounds 200 --local-steps 30 --server-rate 0.01
```

The launcher uses a project virtual environment, the runtime specified by `DAQFL_PYTHON`, or the Codex-bundled Python when accessible. To set up a portable copy on a machine with Python 3.12, run these commands from the project folder.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe daqfl.py --scenario suite
```

## Read the results

- `results/demo/summary.csv` contains the final-round metrics for the 20-round demonstration.
- `results/table-i-suite/summary.csv` contains the 200-round comparison.
- `results/table-i-suite/accuracy-comparison.png` compares the local runs with the paper’s reported DAQFL accuracy from Tables II–VII.
- `results/table-i-suite/update-trace.png` shows client weights and global test scores over 200 rounds.
- `results/sensitivity/summary.csv` compares accuracy weighting against uniform weighting on the four-client fetal long-tail condition. To rerun, add `--sensitivity` and use `--dataset fetal --scenario long-tail --clients 4 --rounds 200 --local-steps 30 --server-rate 0.01`. QFedSGD uses the same local gradients as DAQFL and changes only aggregation weights. In this mode QFedAvg averages parameters uniformly.
- `results/circuit/` contains expressibility, Meyer–Wallach entanglement and output-state noise fidelity. To rerun, choose **DAQFL: Analyze circuit** in VS Code, or run `circuit_analysis.py` with the project Python.
- Each condition contains `setup.json` with data hashes, partition details, sample counts, settings and the majority-class reference. In `rounds.csv`, inspect the client accuracy and weight columns to see how the server update changes from round to round. Confusion-matrix counts are recorded alongside test accuracy and macro-F1.

## Follow-up validation

The follow-up keeps the same datasets, split generator, feature masks, long-tail rules, preprocessing, and train/validation/test separation. It tests two choices that affect training with the published schedule of 200 rounds, 30 local iterations, Adam at 0.01, and the Algorithms 2 and 3 aggregation rule.

- `--client-gradient sum` uploads the sum of the 30 local mini-batch gradients. The original `mean` option uploads their average. Both options send gradients and weight them by client accuracy. The sum makes the server update 30 times larger for the same round inputs.
- `--readout balanced` treats the unused fourth measurement outcome symmetrically across the three fetal-health classes. The paper specifies circuit measurement and margin loss. This readout is a reconstruction choice for the three-class task. The binary measurement stays the same.

The validation study ranks these variants by mean final-round validation accuracy on the two-client IID setting across seeds 42, 43 and 44, with macro-F1 as a tiebreaker. It then evaluates the chosen configuration on held-out rows and applies it across the existing scenarios. Seed 42 repeats the holdout used in the original demo, and seeds 43 and 44 add independent split seeds. The 16-condition sweep uses seed 42. Per-client validation rows were also used for accuracy weighting during training, so selection metrics are development results.

To rerun the selected settings, choose **DAQFL: Run validation-selected wdbc suite** or **DAQFL: Run validation-selected fetal suite** from **Terminal → Run Task**. See `results/paper-alignment/iid-comparison.csv` for the paired comparison with the original implementation, `validation-selection.csv` for configuration selection, and `held-out-summary.csv` for all selected runs.

## Implementation and reproduction choices

- **Circuit.** NumPy simulates the four-qubit statevector on CPU. Standardized features are projected to 15 principal components and combined with a constant reference amplitude. The scaler and projection use only local training rows pooled in the simulator. Fig. 3 motivates one RX–RY–RZ block per wire and a ring of CNOTs. This implementation uses independent rotation angles, the first wire for binary classification, and the first two wires for fetal classification. It maps outcomes 00, 01 and {10, 11} to normal, suspect and pathological. The paper uses PennyLane and PyTorch.
- **Training.** Each client starts from the current shared circuit, takes Adam steps on sampled mini-batches with squared margin loss, and returns the mean of its mini-batch gradients plus accuracy on a client validation split. The optimizer state is reset each round. The parameter-shift rule differentiates the output probabilities and the chain rule gives the loss gradient. Table I sets 200 iterations, 30 local iterations and a learning rate of 0.01. We interpret local iterations as optimizer steps, use 0.01 for both rates in the Table I runs, and explicitly define the loss margins (0.9 and 0.1) and negative-class multiplier (0.5). The quick suite uses a larger server rate as a separate demo configuration.
- **Aggregation.** Algorithms 2 and 3 use the accuracy-normalized weighted sum of client gradients. Equation 20 includes an additional 1/n, enabled with `--equation-20`. If all accuracies are zero, equal weights keep the update defined. The QFedAvg baseline averages the local quantum parameters by client training-set size and shares the circuit, initial parameters and batch samples with DAQFL. The paper also reports classical FedAvg, DTQFL and FedQCNN, which are outside this implementation. QFedAvg changes both the weighting and whether weights or gradients are transmitted, so its comparison does not isolate the weighting rule.
- **Distributions.** The suite runs IID with 2, 4 and 8 clients, three levels of feature overlap with 4 clients, and long-tail with 2 and 4 clients. Feature-skewed clients share approximately 80%, 50% or 20% of the original columns and receive disjoint portions of the rest. Missing standardized columns are zeroed before projection. Long-tail clients keep one quarter of each minority class assigned to them. This reduces sample counts for those clients and deliberately leaves some training rows unassigned. The global test set always uses the complete feature vector and a stratified 20% holdout. The seed is 42 by default.
- **Interpretation.** These runs are a single-seed reconstruction. The source does not specify enough detail to recover its original splits, preprocessing, multiclass measurement, or F1 averaging exactly. Use the local scores as measurements of this implementation. The pooled preprocessing and single-process client simulation also mean this is a research benchmark, without a deployed privacy mechanism.
- **Circuit analysis.** The expressibility estimate uses 10,000 pairs of states initialized at |0000⟩ and independently drawn rotation angles in [−π, π], with 50 fidelity bins. Entanglement is averaged over 10,000 sampled states. The noise check applies the specified Kraus channel independently to each output wire with the same probability and averages fidelity to the ideal outputs over 256 circuits. The combined check applies bit flip, phase flip and amplitude damping in that order. These are local circuit diagnostics with a specified noise placement. The paper’s circuit comparators and exact noise table settings are outside this run.

## Data sources

For a fresh clone, create a `data` folder beside `daqfl.py`. Extract `wdbc.data` from the UCI Wisconsin Diagnostic download and `fetal_health.csv` from the Kaggle Fetal Health Classification download into that folder. The benchmark inputs are available from the sources below. Each run records their SHA-256 hashes in `setup.json`.

- Wisconsin Diagnostic Breast Cancer, Wolberg et al., UCI Machine Learning Repository, CC BY 4.0. [Dataset and citation](https://doi.org/10.24432/C5DW2B)
- Fetal Health Classification, the CSV distributed by Larxel, derived from the UCI cardiotocography data. [Fetal Health CSV source](https://www.kaggle.com/datasets/andrewmvd/fetal-health-classification) · [UCI cardiotocography source](https://doi.org/10.24432/C51S4N)
