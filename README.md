# Grover-s-algorithm-
Implementation of Grover's Algorithm

A Qiskit-based implementation of Grover's Search Algorithm. This project demonstrates how a quantum computer can search an unsorted database more efficiently than a classical computer by using amplitude amplification.

Overview

Grover's Algorithm is one of the most important quantum algorithms. It provides a quadratic speedup for unstructured search problems.

For a database containing N possible items:

Classical search requires approximately O(N) queries
Grover's Algorithm requires approximately O(√N) queries

The algorithm works by repeatedly increasing the probability of measuring the desired target state while decreasing the probability of all other states.

How It Works
1. Superposition

The algorithm begins by applying Hadamard gates to all qubits, creating an equal superposition of every possible state.

For example, with 3 qubits:

000
001
010
011
100
101
110
111

Initially, each state has the same probability.

2. Oracle

The Oracle marks the target state by applying a phase flip.

For example, if the target is:

101

the Oracle changes only that state's phase while leaving all others unchanged.

3. Diffuser

The Diffuser performs amplitude amplification by reflecting amplitudes about their mean value.

This increases the probability of the target state and decreases the probability of non-target states.

4. Iteration

The Oracle and Diffuser are repeatedly applied.

Each iteration concentrates more probability onto the target state until it becomes highly likely to be measured.

5. Measurement

After the optimal number of iterations, the qubits are measured.

The target state should appear with a very high probability.

Features
Configurable number of qubits
Single-target search
Multi-target search
Oracle construction
Diffuser implementation
Amplitude amplification visualisation
Measurement histograms
Classical vs quantum runtime comparison
Example Results

The simulator demonstrates:

Growth of target-state probability after each Grover iteration
High measurement success rates for target states
The quadratic speedup of Grover's Algorithm compared to classical search
