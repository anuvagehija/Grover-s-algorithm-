#Grover's algorithm 

import numpy as np
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator


#oracle - flips the sign of each target state 

def build_oracle(n_qubits: int, targets: list ) -> QuantumCircuit:

    qc = QuantumCircuit(n_qubits, name= 'Oracle')
    for target in targets:
        flip_mask = [i for i in range(n_qubits) if not (target >> i & 1) ]
        if flip_mask:
            qc.x(flip_mask)
        qc.h(n_qubits -1)
        qc.mcx(list(range(n_qubits -1)), n_qubits -1)
        qc.h(n_qubits -1)
        if flip_mask:
            qc.x(flip_mask)
    return qc


#amplitude amplification ->  diffuser increases the targets probablity 
#performs inversion about the mean then reflects every amplitude about that mean 
def build_diffuser(n_qubits: int) -> QuantumCircuit:
    qc = QuantumCircuit(n_qubits, name='Diffuser')
    qc.h(range(n_qubits))
    qc.x(range(n_qubits))
    qc.h(n_qubits - 1)
    qc.mcx(list(range(n_qubits - 1)), n_qubits - 1)
    qc.h(n_qubits - 1)
    qc.x(range(n_qubits))
    qc.h(range(n_qubits))
    return qc

#finding an optimal number of iterations 

def optimal_iterations(n_qubits: int, n_targets: int = 1) -> int:
    N = 2 ** n_qubits
    return max(1, int(np.floor((np.pi / 4) * np.sqrt(N / n_targets))))


#full grover circuit - > builds the complete Grover algorithm circuit 
def build_grover_circuit(n_qubits: int, targets: list,
                          n_iters: int = None) -> QuantumCircuit:
    if n_iters is None:
        n_iters = optimal_iterations(n_qubits, len(targets))

    oracle   = build_oracle(n_qubits, targets)
    diffuser = build_diffuser(n_qubits)

    q = QuantumRegister(n_qubits, 'q')
    c = ClassicalRegister(n_qubits, 'c')
    qc = QuantumCircuit(q, c)

    qc.h(q)
    qc.barrier(label='init')
    for i in range(n_iters):
        qc.compose(oracle,   inplace=True)
        qc.compose(diffuser, inplace=True)
        qc.barrier(label=f'iter {i+1}')
    qc.measure(q, c)
    return qc



#statevector snapshots
def get_amplitude_snapshots(n_qubits: int, targets: list,
                             n_iters: int = None) -> list:

    if n_iters is None:
        n_iters = optimal_iterations(n_qubits, len(targets))

    oracle   = build_oracle(n_qubits, targets)
    diffuser = build_diffuser(n_qubits)

    snapshots = []
    qc = QuantumCircuit(n_qubits)
    qc.h(range(n_qubits))
    snapshots.append(np.abs(Statevector(qc).data) ** 2)

    for _ in range(n_iters):
        qc.compose(oracle,   inplace=True)
        qc.compose(diffuser, inplace=True)
        snapshots.append(np.abs(Statevector(qc).data) ** 2)

    return snapshots


#runs the grover circuit and returns the measurement counts
def run_grover(n_qubits: int, targets: list,
               n_iters: int = None, shots: int = 4096) -> dict:
    qc  = build_grover_circuit(n_qubits, targets, n_iters)
    sim = AerSimulator()
    return sim.run(qc, shots=shots).result().get_counts()


#makes histograms 
def plot_amplitude_steps(n_qubits: int, targets: list,
                          save_path: str = "amplitude_steps.png"):
    n_iters   = optimal_iterations(n_qubits, len(targets))
    snapshots = get_amplitude_snapshots(n_qubits, targets, n_iters)
    N         = 2 ** n_qubits
    labels    = [format(i, f'0{n_qubits}b') for i in range(N)]
    colors    = ['tomato' if i in targets else 'steelblue' for i in range(N)]

    n_plots = len(snapshots)
    ncols   = min(n_plots, 3)
    nrows   = (n_plots + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(5 * ncols, 3.5 * nrows), squeeze=False)
    fig.suptitle(
        f"Grover's Algorithm — {n_qubits} qubits  (N={N})\n"
        f"Targets: {[format(t, f'0{n_qubits}b') for t in targets]}   "
        f"Optimal iterations: {n_iters}",
        fontsize=13, fontweight='bold'
    )

    flat_axes = [axes[r][c] for r in range(nrows) for c in range(ncols)]

    for idx, probs in enumerate(snapshots):
        ax = flat_axes[idx]
        ax.bar(range(N), probs, color=colors, edgecolor='white', linewidth=0.5)
        mean_p    = np.mean(probs)
        success_p = sum(probs[t] for t in targets)
        ax.axhline(mean_p, color='orange', lw=1.5, ls='--',
                   label=f'mean = {mean_p:.3f}')
        title = "Initial |s⟩" if idx == 0 else f"After iteration {idx}"
        ax.set_title(f"{title}\nP(target) = {success_p:.4f}", fontsize=9)
        ax.set_xticks(range(N))
        ax.set_xticklabels(labels, rotation=45, fontsize=7)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel('Probability', fontsize=8)
        ax.legend(fontsize=7)

    for idx in range(n_plots, nrows * ncols):
        flat_axes[idx].set_visible(False)

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Amplitude steps saved → {save_path}")


#plots classical vs quantum runtime and compares it
def plot_runtime_comparison(max_qubits: int = 20,
                             save_path: str = "runtime_comparison.png"):

    n_range   = np.arange(1, max_qubits + 1)
    N_vals    = 2.0 ** n_range
    classical = N_vals / 2
    quantum   = (np.pi / 4) * np.sqrt(N_vals)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.fill_between(N_vals, quantum, classical, alpha=0.12, color='green',
                    label='Quantum advantage region')
    ax.loglog(N_vals, classical, 'o-', color='tomato',    lw=2.5,
              markersize=4, label='Classical: O(N/2)')
    ax.loglog(N_vals, quantum,   's-', color='steelblue', lw=2.5,
              markersize=4, label='Grover: O(π/4 · √N)')

    # Annotate the three portfolio qubit sizes
    for n in [2, 3, 4]:
        N   = 2 ** n
        c_q = N / 2
        g_q = (np.pi / 4) * np.sqrt(N)
        ax.annotate(f'n={n}, N={N}',
                    xy=(N, c_q), xytext=(N * 1.8, c_q * 2.5),
                    fontsize=8, color='tomato',
                    arrowprops=dict(arrowstyle='->', color='tomato', lw=1))
        ax.plot(N, g_q, 's', color='steelblue', markersize=8)

    # Speedup ratio at max_qubits
    N_max   = 2 ** max_qubits
    speedup = (N_max / 2) / ((np.pi / 4) * np.sqrt(N_max))
    ax.text(0.97, 0.07,
            f"At N = 2^{max_qubits}:  Grover is ×{speedup:,.0f} faster",
            transform=ax.transAxes, ha='right', fontsize=10,
            bbox=dict(boxstyle='round,pad=0.4', facecolor='lightyellow',
                      edgecolor='orange', alpha=0.9))

    ax.set_xlabel('Database size N (log scale)', fontsize=12)
    ax.set_ylabel('Number of queries (log scale)', fontsize=12)
    ax.set_title("Classical Linear Search vs Grover's Algorithm\n"
                 "Query Complexity Comparison", fontsize=13, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, which='both', alpha=0.3)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Runtime comparison saved → {save_path}")

#measurement histogram 
def plot_measurement(counts: dict, n_qubits: int, targets: list,
                     title: str = "", save_path: str = "measurement.png"):
    N      = 2 ** n_qubits
    labels = [format(i, f'0{n_qubits}b') for i in range(N)]
    total  = sum(counts.values())
    probs  = [counts.get(lbl, 0) / total for lbl in labels]
    colors = ['tomato' if i in targets else 'steelblue' for i in range(N)]

    fig, ax = plt.subplots(figsize=(max(8, N * 0.6), 4))
    ax.bar(range(N), probs, color=colors, edgecolor='white')
    ax.set_xticks(range(N))
    ax.set_xticklabels(labels, rotation=45, fontsize=9)
    ax.set_ylabel('Measured probability')
    ax.set_ylim(0, 1.05)
    success = sum(probs[t] for t in targets)
    ax.set_title(
        f"{title}\nTargets: {[format(t, f'0{n_qubits}b') for t in targets]}"
        f"   P(success) = {success:.4f}",
        fontsize=11, fontweight='bold'
    )
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color='tomato',    label='Target state(s)'),
                        Patch(color='steelblue', label='Non-target states')],
              fontsize=9)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Measurement histogram saved → {save_path}")

    #the main demo 
def demo_grover(n_qubits: int, targets: list, label: str = ""):
    N       = 2 ** n_qubits
    n_iters = optimal_iterations(n_qubits, len(targets))

    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"  n={n_qubits}  N={N}  targets={[format(t,f'0{n_qubits}b') for t in targets]}")
    print(f"  Optimal iterations: {n_iters}  "
        f"(floor(π/4 × √({N}/{len(targets)})) = "
        f"floor({(np.pi/4)*np.sqrt(N/len(targets)):.3f}))")
    print(f"{'='*60}")

    snapshots = get_amplitude_snapshots(n_qubits, targets, n_iters)
    success_sv = sum(snapshots[-1][t] for t in targets)
    print(f"  Statevector P(success): {success_sv:.6f}")

    counts  = run_grover(n_qubits, targets, n_iters, shots=4096)
    total   = sum(counts.values())
    success_shot = sum(counts.get(format(t, f'0{n_qubits}b'), 0)
                    for t in targets) / total
    print(f"  Shot-based  P(success): {success_shot:.4f}")

    slug = label.lower().replace(' ', '_').replace('=','').replace(',','')
    plot_amplitude_steps(n_qubits, targets, save_path=f"amplitude_{slug}.png")
    plot_measurement(counts, n_qubits, targets, title=label,
                    save_path=f"measurement_{slug}.png")
    return success_sv, success_shot


if __name__ == "__main__":
    demo_grover(2, targets=[2],    label="2-qubit, target=10")
    demo_grover(3, targets=[5],    label="3-qubit, target=101")
    demo_grover(4, targets=[11],   label="4-qubit, target=1011")
    demo_grover(3, targets=[3, 6], label="3-qubit, multi-target=011,110")
    plot_runtime_comparison(max_qubits=20, save_path="runtime_comparison.png")
    print("\nAll outputs saved.")